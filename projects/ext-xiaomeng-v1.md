---
id: proj-ext-xiaomeng-v1
references:
  - C:/AI/小梦/docs/architecture/project-operating-laws.md
  - C:/AI/小梦/docs/migration/source-inventory.md:3
  - C:/AI/小梦2/AGENTS.md:1-38
  - code/ext-xiaomeng-v1/docs/
  - "外部论文/上游仓库未记录"
title: 小梦 v1（C:\AI\小梦）——小梦2 的前身，九条工程法与"不得声称的能力"清单的出处
type: project
status: archived
created: 2026-11-01
updated: 2026-11-01
summary: 小梦2 的前身树（无 git）。九条工程法：完整项目、主体连续性、人类参照、禁未批准专用化、热插拔感官、持续探索、保留、证据、边界优先；另有一份显式的"不得声称的能力"清单与权限包含模型 —— 每个动作必须过目标包含、ActionGate 授权与独立前后验证才产生学习证据。AGENTS.md 1-38 行与 小梦2 逐行相同。
tags: [小梦, 前身, 工程法, 证据门槛, 权限包含, 具身学习]
source_paths:
  - C:/AI/小梦
  - C:/AI/小梦/README.md
  - C:/AI/小梦/AGENTS.md
  - C:/AI/小梦/docs/architecture/project-operating-laws.md
  - C:/AI/小梦/docs/architecture/final-subject-product-spec.md
  - C:/AI/小梦/docs/architecture/unified-lifecycle.md
  - C:/AI/小梦/docs/architecture/training-readiness.md
  - C:/AI/小梦/docs/architecture/language-grounding-evaluation.md
  - C:/AI/小梦/docs/migration/source-inventory.md
  - C:/AI/小梦/docs/cleanup-record-2026-09-07.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 9
  notes: "读全文：README(28) · AGENTS(39) · project-operating-laws(93) · final-subject-product-spec(118) · unified-lifecycle(28) · training-readiness(99) · language-grounding-evaluation(29) · source-inventory(16) · cleanup-record(26) = **该树 10 个 md 里的 9 个**；全部 9 份已逐字抢救（哈希 MATCH，26,943 B）。**192 个 py 实现未读** ⇒ 判 partial"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 C:/AI/小梦，会永久失去：(1) **192 个 py 源码** —— 也就是这九条法的**实现**：ActionGate 授权、body_outcome 分离、器官健康注册表与权限作用域、hash-chained 标准事件存储、桌面适配器（速率限制/目标校验/帧差验证）、P1 账本 + WAL 桥、候选注册表与回滚；(2) `src/` 之外的 `tests/` 与配置。**已抢救**：全部 9 份 md（含九条法、产品边界、生命周期证据规则、训练就绪边界、语言接地评估协议、迁移清单、清理台账）⇒ `code/ext-xiaomeng-v1/docs/`。**可丢弃的部分**：105,435 个文件里绝大多数是 pytest 运行残留（`.pytest-basetemp-*`、`.pytest-tmp-*`、`.pytest-adapt-*`、`_doctor_probe*` 等数十个临时目录），属 runner 中间物（**仅为建议**，未核对是否被测试引用）。"
salvaged_code:
  - code/ext-xiaomeng-v1/docs/README.md
  - code/ext-xiaomeng-v1/docs/AGENTS.md
  - code/ext-xiaomeng-v1/docs/project-operating-laws.md
  - code/ext-xiaomeng-v1/docs/final-subject-product-spec.md
  - code/ext-xiaomeng-v1/docs/unified-lifecycle.md
  - code/ext-xiaomeng-v1/docs/training-readiness.md
  - code/ext-xiaomeng-v1/docs/language-grounding-evaluation.md
  - code/ext-xiaomeng-v1/docs/source-inventory.md
  - code/ext-xiaomeng-v1/docs/cleanup-record-2026-09-07.md
---

## 是什么

`C:\AI\小梦` 是 `C:\AI\小梦2` 的**前身树**（两棵树均创建于 2026-09-07，`C:/AI/通用智能/项目现状梳理与通用智能路线_20260907.md:21` 记载"并存，需确认哪棵是活跃树"）。**该树没有 `.git`**（`Test-Path .git` = False）—— 这正是 T58 事故里"唯一兜底是 `__pycache__`"的背景（见 `exp-ext-t58-self-injury`）。

README 自我定位（`README.md:3-5`）：

> **XiaoMeng is an evidence-governed multimodal embodied-learning research runtime.** It does not treat an executor acknowledgement, a simulator result, or a model guess as verified knowledge. The runtime binds observation, prediction, action, independent outcome verification, durable ledger evidence, governed memory, and candidate learning into one lifecycle.

**状态自述**（`README.md:18-20`）：研究运行时地基；DN-Growth 组件保持 candidate/infrastructure contracts，直到生产端到端证据确立更窄的已验证能力。**"脱离完整运行时的最小实现、工具实验、未保留的训练结果都不算进展"**（`:22-25`）。

## 到哪一步（事实层）

- 规模：**`md=10, py=192, 全部文件=105,435`**。
- `docs/` 三项：`architecture/`（6 份：`project-operating-laws`、`final-subject-product-spec`、`unified-lifecycle`、`training-readiness`、`language-grounding-evaluation`）、`migration/source-inventory.md`、`cleanup-record-2026-09-07.md`。
- **本卡已读完该树 10 个 md 中的 9 个**（全部逐字抢救），只余 192 个 py 未读。

## 结论与留下的资产（语义层）

### 1) 九条不可谈判工程法（`docs/architecture/project-operating-laws.md:9-38`，逐条）

1. **完整项目法**：最小实现、玩具循环、脱离的 demo、工具优先的替代**都不算进展**；任何实现必须跑真实 `xiaomeng` runtime 并在项目中**留下被保留的能力**。
2. **主体连续性法**：主体是持续运行的感觉→状态→预测→探索→行动→验证→记忆→学习→恢复回路；**条件触发助手或有限一次性脚本不是主体回路**。
3. **人类参照法**：通用性的参照是**人如何在环境中观察、行动、学习、迁移、工作**；**现有 AI 产品范式不是设计目标**。
4. **禁未批准专用化法**：不许加任务/游戏/设备/领域专用路径，除非通用主体需要**且用户先明确批准**。
5. **热插拔感官法**：每个感官是可独立 可用/降级/不可用/禁用 的器官，可在运行时挂载或移除，**且不替换缺失证据、不重置主体状态**。
6. **探索与观察法**：学习来自持续观察与主动探索，**不能被降级为一堆条件触发器、脚本标签或预声明任务处理器**。
7. **保留法**：训练结果只在**全项目验证**后才保留；但一旦保留就成为主体持久状态的一部分 —— 后续训练可以扩展它，或被拒绝/回滚，**不得静默丢弃先前已验证的能力**。
8. **证据法**：派发、预测、记忆选择、候选状态**本身都不是学习**；要求从观察到独立验证的**一条因果绑定链**。
9. **边界优先法**：实现能力前先记录"现在做不到什么"和"什么证据能让它被允许"；**任何必需环节未接通时不许声称该能力**。

### 2) 显式的"不得声称的能力"清单（`project-operating-laws.md:42-84`，这是最可复用的形态）

该节标题写着"**以下是当前树的显式非能力；它们是阻塞事实，不是永久理论限制**"，逐条点名，例如：`AdaptiveCore` 是有界候选生长组件、**不是**运行时状态中心，本身不能确立数字生命/连续性/意识/通用智能；桌面生命周期只把真实 `DesktopFrame` 转成低亮度统计，**不表示对象、空间关系、文本、运动、可供性、2D/3D 结构或场景含义**；Snake 适配器与 `AdaptiveCore` 是两条独立路径；桌面与 `P1AuditBridge` 各发一个预测 ⇒ **一个动作还没有唯一权威的预测生命周期**；治理化记忆只是存储与策略基础设施，生命周期尚未把它同步/选择/喂进假设与动作决策；评估的前后条件与结果比较是占位符，**不提供语义或独立世界状态验证**；候选晋升不强制真实留出/硬负例/安全/恢复/回归门，生产指针不持久；没有带持久逻辑时钟、暂停/恢复、崩溃恢复、持久主体状态检查点的连续主体调度器；音频/文本/视觉还不是喂给同一共享自适应状态的器官系统，跨模态接地与迁移不完整；桌面生命周期保留帧摘要与低层状态，**但不保留完整捕获像素产物 ⇒ 视觉证据还不能从桌面事件链完整重放**；视觉路径有意把帧压成固定签名 ⇒ **不是人类级场景理解**；最后一条：**不得声称**任意游戏游玩、无限制桌面工作、绘画、编程、软件开发、开放世界探索或长期主体连续性。

### 3) 称能力"完成"所需的证据（`project-operating-laws.md:86-93`）

能力必须在**完整项目运行时**中执行，配真实传感器与执行器适配器、**一条**因果的预测/动作/结果身份、独立验证、持久主体状态、重启恢复，以及**留出评估显示已验证经历改变了后续预测与行为**；被保留的状态必须能从下一次运行寻址，**且上一个最佳已验证代必须可恢复**。

### 4) 产品边界与权限包含（`final-subject-product-spec.md`）

- **一个可安装的 Windows 包**；首次启动测量主机并选择有界运行档；档位可降捕获率/分辨率/并发/模型大小，**但必须保持同一主体状态与同一因果生命周期** —— "慢的电脑得到的是更慢的主体，不是另一个任务专用程序"（`:11-15`）。
- **UI 隐藏时主体仍然活着**；暂停/停止/注销/睡眠/崩溃/重启都是显式生命周期状态；**重启恢复最后一次持久提交的主体检查点，绝不静默换成新的 demo 状态**（`:17-20`）。
- 两个界面（控制面板 + 悬浮窗）**背靠同一运行时**；悬浮窗**不拥有**独立记忆、策略或动作回路（`:24-31`）。
- 语音模式把原始麦克风与电脑音频送进音频器官；**主体直接听音频，任何显示出来的转写是独立的观察文本流，绝不当作音频体验的来源**；语音可关闭而文本与其它器官继续（`:33-36`）。
- **权限作用域是每个事件与每次记忆准入的一部分**；"动作在其目标、参数、作用域、授权与可逆性绑定之前不可能"；运行时捕获前后观察并要求**独立验证**之后该 episode 才可影响学习（`:51-54`）。
- 通用身体回路（`:58-64`）：`observe -> maintain subject state -> predict -> choose/explore -> request/verify permission -> act -> observe -> independently verify -> remember -> learn -> checkpoint -> continue or recover`；**回路与环境无关**：屏幕像素、音频、文本、指针状态、命令结果都是**器官，不是各自的任务 agent**；插件只能通过同一套健康/事件/权限/验证契约提供新器官，**不得注入隐藏任务处理器或第二个学习器**。
- 目标：**人类式迁移**跨 2D/3D 界面、游戏、创作工具、开发工具与日常桌面工作；**环境适配器只允许暴露原始观察与安全动作，不允许把游戏规则编码成专用策略**（`:79-84`）。
- 训练与保留契约（`:88-94`）：episode 只在**一个预测身份绑定**其观察/授权/动作/回执/后观察/验证/记忆/学习记录时才计数；已验证结果写进持久主体状态；上一个最佳已验证代保持可恢复；新一代必须过留出、传感器丢失、拒绝、重启与回归检查才能替换活跃代。

### 5) 生命周期与证据规则（`unified-lifecycle.md`）

**唯一权威路径**（`:5-9`）：`health-gated organ -> canonical event -> causal episode -> ActionGate -> contained execution -> independent verification -> immutable episode -> candidate transition learner`。

**六条证据规则**（`:11-19`）：① 缺失或禁用的器官**不产生替代样本**；② 观察、动作与验证记录必须同一会话同一环境并**严格因果有序**；③ **执行器派发不是结果验证**；④ 只有 `VERIFIED` episode 可作正学习证据，`FAILED` 与 `INCONCLUSIVE` 作为约束保留；⑤ **重复成功不足以声称技能** —— 初始状态必须变化且至少有**三次独立已验证 episode**；⑥ 候选学习器**不得原地改变活跃行为**。

**桌面边界**（`:26-28`）：桌面器官**默认关**；启用必须配置包含边界（允许的进程 / 标题 / 屏幕区域）；只接受指针移动/点击、按键、文本输入；拒绝隐式目标选择、不支持的动作类型、超频、捕获失败、目标不匹配与重复验证失败 —— **任何此类失败都会停止身体**。

### 6) 语言接地评估协议（`language-grounding-evaluation.md`）

- **每个声明都在冻结 manifest 里当行为评估，而不是当流畅文本评估**（`:3`）。
- 五类必需集合（`:5-11`）：`protected_baseline`（既有视觉/动作能力与安全行为）、`new_capability`（熟悉语境中被教的符号）、`transfer_holdout`（未见位置/版式/初始状态/说话人/语境）、`hard_negative`（换掉的对象、否定、无变化结果、无关的近旁音频）、`recovery_set`（缺失/损坏音频、验证器歧义、重启、撤销与回滚）。
- 协议（`:15`）：`pre_test -> teaching_input -> independent_attempt -> real_result -> post_test`。
- **转写、嵌入、相似度分数、定义或模型解释只能产生候选，不能晋升证据**（`:17`）。
- 测量清单（`:19-21`）：referent/action 准确率、验证精确率与召回率、歧义下的弃答/校准、迁移成功率、**安全负例中的不安全动作必须为 0**、恢复成功率、旧能力保持、延迟、资源占用、来源/泄漏检查；对照必须含固定策略、随机策略、仅视觉/仅音频检索、**关键词解析器作负对照**、LLM 关闭路径。
- 器官缺失时（`:23-27`）：对应 provider **不发事件**、接地判定**保持未决**；非语言的视觉/动作学习**必须单独计分**，不得报成语言理解。

### 7) 迁移与清理（这是"别把一次施工当能力"的两份台账）

- `docs/migration/source-inventory.md:3-16`：新运行时**有意**从 `C:\AI\xiaomeng成品\实现` 拷入选定模块为包内模块 —— 认知（`cognitive_contracts`/`environment_adapter`/`cognitive_workspace`/`agent_core`）、授权（`action_gate`/`body_outcome`）、DN 证据（`p1_ledger_core`/`p1_ledger_wal`）、DN 记忆（`dn_memory_consumer`/`dn_memory_governance` + 治理日志）、适应（`dn_adaptive_core`）、视觉/沙箱。**不迁移**：legacy `main.py`、已归档 DN 版本、直接 legacy 屏幕操作、demo、随机/合成回退回路、旧通用记忆库、生成的日志/缓存、多 GB 知识文件、模型资产、硬编码路径/服务代码。末句：**"迁移不意味着任何被拷入的候选组件是已验证的生产能力或 通用智能 证据。"**
- `docs/cleanup-record-2026-09-07.md:3-26`：删掉**生成的连续屏幕录像**与失败/空运行输出（`frames/`、`.npy` 录像、无 episode 的观察型运行、pytest 临时目录），保留 `src/`、测试与配置、episode 清单、P1/WAL/检查点/信任锚与治理记录、候选与评估元数据、**捐助项目 `C:\AI\xiaomeng成品`**、模型资产与用户文件。清理后的运行时政策：连续观察留在**有界内存/GPU 缓冲**里、**不持久化成屏幕录像**；只持久化紧凑的观察元数据与关键动作前后证据；**任何生成的帧产物要作训练证据，必须先验证其尺寸、哈希、来源窗口与出处**。

## 坑与教训

1. **两棵树里有两份几乎相同的 README/AGENTS，而其中一棵没有 git** ⇒ 任何"只改一边"都会造成**双份真相**。小梦2 后来用 junction 链接技能根、只留一份权威（`C:/AI/小梦2/AGENTS.md:90-107`：复制方案"结构上无法保持诚实"，实测出现 68,529 B vs 74,840 B 的陈旧第二份副本）。
2. **根目录临时目录爆炸**：`.pytest-basetemp-*`、`.pytest-tmp-*`、`.pytest-adapt-*`、`_doctor_probe*` 等数十个带时间戳目录占掉 105,435 个文件里的绝大部分 —— **运行残留堆在项目根**会显著拖慢全树扫描。
3. **"迁移/拷入"最容易被读成"已具备"**：迁移清单末句专门写了一句否掉这种读法 ⇒ **拷贝 ≠ 能力，这是要写进台账的**。
4. **屏幕录像是"证据"与"垃圾"的两面**：它被删是因为不可控增长，但清理记录同时立下规则 —— **想用生成的帧当训练证据，必须验证尺寸/哈希/来源窗口/出处**（否则就是无出处数据）。

## 待办 / 可清理项

- **仅为建议**：`_doctor_probe*`、`.pytest-basetemp-*`、`.pytest-tmp-*`、`.pytest-adapt-*`、`.pytest-clean-*` 等目录可标 `cleanup_candidate`；但项目自身有过"看起来像备份的东西其实是判据锚点"的先例（`C:/AI/小梦2/AGENTS.md:109-116`），**删除前必须逐个核对是否被测试引用**。
- 未读资产：**192 个 py**（九条法的实现）。这是本卡停在 `partial` 的唯一原因。

> **删除就绪度口径**：`C:\AI\小梦` 能否删除以本卡为准（本项目唯一 project 卡），当前 `partial` —— md 层已全部抢救，实现层（192 py）未抢救。

## ★ 原理（它为什么这么做 / 机制是什么）

**边界优先 + 完整项目**：九条工程法要求"先记录现在做不到什么、要什么证据才算完成"，并禁止用最小实现/玩具循环/工具实验冒充进展；安全模型是"器官可热插拔、缺失器官不产生合成替代数据、每个动作必须过目标包含 + ActionGate 授权 + 独立前后验证"。

## ★ 参考了什么

- **本仓自持工程法（已逐字抢救 9 份）**：`docs/architecture/project-operating-laws.md`(九条法 + 显式"不得声称的能力"清单)、`final-subject-product-spec.md`、`unified-lifecycle.md`、`training-readiness.md`、`language-grounding-evaluation.md`、`docs/migration/source-inventory.md`、`docs/cleanup-record-2026-09-07.md`。
- **上游母项目**：`source-inventory.md:3` 逐字 —— 新运行时有意识地**从 `C:\AI\xiaomeng成品\实现` 拷入选定模块为包内模块**（认知/授权/DN 证据/DN 记忆/适应/视觉六类）。
- **姊妹件**：`C:/AI/小梦2/AGENTS.md:1-38` 与本仓 `AGENTS.md:1-38` 逐行相同（同一套法条）。
- **论文/外部仓库**：**未记录**（该边的法条与实现均为自持）。