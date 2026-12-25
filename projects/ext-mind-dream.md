---
id: proj-ext-mind-dream
title: "D:\\幻梦 — 细胞种子连续生命：唯一入口、红线与 9872→10639 拍对账"
type: project
status: paused
created: 2026-12-18
updated: 2026-12-24
summary: "细胞种子连续生命（10639 拍/20 细胞/151 线）。原目录主体已删，只剩 pytest 残留 35 MB；唯一活体存档为 subject.json（402,813,004 B，SHA 复核一致；体积超限未随本仓发布，留在私有库）。README 记 9872 已过时；767 拍无回执。红线：给种子身体世界不替它造脑；目标未证；续命只能从私有库的主体存档。"
tags: [连续生命, 细胞种子, 数字生命, 自组织, 红线, 事故教训, 唯一存档, 回执]
source_paths:
  - D:/幻梦
  - D:/幻梦/README.md
  - D:/幻梦/AGENTS.md
  - D:/幻梦/docs
  - D:/幻梦/evidence
  - D:/幻梦/seed
  - D:/幻梦/scripts
  - D:/幻梦/work/life/subject.json
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 9
  notes: "读 README 全文（204 行）、AGENTS、docs/{THEORY,FORGETTING_CONTRACT,LOCAL_SIGNAL_RESEARCH,RETROSPECTIVE}.md、seed/cell.eq、evidence/formula_life_from_9808.json 与 audit_gap_9872_10639.json 的字段与关键值；目录、文件大小、git 状态/HEAD 实测。docs/ 其余 21 篇、seed 其余源码（含 core.py 242 KB 只复制未逐行读）、mind_seed、tests、scripts 其余、work/ 13.57 GB 原始存档/日志均未通读。"
deletion_readiness: keep
what_would_be_lost: "若现在删 D:\\幻梦，会永久失去：(1) 唯一活体存档 work/life/subject.json（402,813,004 B，SHA-256 36c25970b9089a4502fcf05c31e114e2733585fbacb8fedda33f64e112ad3d11，审计时三时钟=10639，含 20 细胞/151 非零连线）；同一主体只能从该存档续，删除不可重生成，README 明禁恢复/重放/清理旧 work。(2) work/ 65,180 文件 / 14,566,122,925 B（13.57 GB）内的旧 subjects、归档实验、checkpoint、日志；本次只复制了 14 份 evidence 回执与 7 个源码文件，其余约 13.56 GB 未进库。(3) 未复制的源码/文档：mind_seed/ 49 文件 1,866,840 B（旧 CLI/运行时，非现行）、seed/tests 18 个测试文件、tests/ 223 文件 3,822,695 B、scripts 其余（含 verify_seed_rules.py 30,429 B、teach.py 208,327 B 等）、receipts/ 64 文件 418,810 B、docs/ 其余 15 篇（含 STATUS 71,041 B、LEARNING_CURRICULUM 51,109 B、THEORY_ALIGNMENT_PLAN 58,830 B、COMPLETE_MODEL_BLUEPRINT 43,237 B、原始 theory/幻.txt 433,757 B 等）、.git 历史 1,143 文件 10,509,014 B；archive/ 1,208 文件 110,854,430 B。"
reproduce: |
  1) 先读 code/proj-ext-mind-dream/README.md（唯一现行入口，204 行）→ AGENTS.md → docs/THEORY.md（原始理论出处与撤回）→ docs/LOCAL_SIGNAL_RESEARCH.md → docs/RETROSPECTIVE.md；再看 evidence/formula_life_from_9808.json 与 evidence/audit_gap_9872_10639.json。
  2) 复算已记读数（只读，不跑生命）：读 formula_life_from_9808.json 的 tissue_at_save / growth_at_save / actual_delta / reaction_queries / end_clocks；读 audit_gap_9872_10639.json 的 endpoint_discrepancy、growth、behaviour_that_can_still_be_read、how_the_767_beats_divide。本卡已把 14 份回执原文复制进 code/proj-ext-mind-dream/evidence/；manifest 给 SHA-256，可与原件对账。
  3) 复算细胞规律：读 seed/cell.eq（33 行）与 README.md:38-42；每个 tick 的相期/激发/膜电压/预测/后果修正/分裂份额全在方程文件。原子核心实现在 seed/core.py（242,608 B，已逐字复制）；器官/世界/接合在 seed/{shell,world,contact,kernel}.py 与 scripts/world_live.py（均已复制）。
  4) 禁止重跑已结算生活：README.md:45,197 与审计说明同一主体只能从最后完整点续，旧档不重放、不改题序、不以新生命换结果；本卡仅整理，未调用任何生活/教学/生成脚本。
  5) 当前真实端点以 work/life/subject.json（未复制，13.70 GB 内）与 audit_gap_9872_10639.json 为准；README 所写 9872 已过时（审计明确结论）。若从库内重建，只能重建理论/规则与读取已复制回执，不能重建唯一主体存档。
references:
  - "D:/幻梦/docs/theory/幻.txt（原始《幻》，433,757 B，SHA-256 40d69124…134fcbacb；最终 Θ_WF 2.0 第 24186–26076 行，工程方向 27642–28447 行；未复制）"
  - "D:/幻梦/docs/THEORY.md（原文定义、前提与撤回索引）"
  - "D:/幻梦/docs/FORGETTING_CONTRACT.md（遗忘/压缩/回滚合同）"
  - "D:/幻梦/docs/LOCAL_SIGNAL_RESEARCH.md:20-25（外部参考：Kagan 等 Neuron 2022 https://doi.org/10.1016/j.neuron.2022.09.001；Attinger 等 Cell 2017 https://pubmed.ncbi.nlm.nih.gov/28602353/；Holtmaat 等 Nature 2006 https://pubmed.ncbi.nlm.nih.gov/16791195/；Korotkevich 等 Dev Cell 2017 https://pmc.ncbi.nlm.nih.gov/articles/PMC5300053/）"
  - "D:/幻梦/seed/cell.eq（单细胞出生/活动/学律/发起/分裂方程）"
  - "D:/幻梦/seed/core.py（242,608 B 核心实现）"
salvaged_code:
  - "code/proj-ext-mind-dream/README.md"
  - "code/proj-ext-mind-dream/AGENTS.md"
  - "code/proj-ext-mind-dream/docs/THEORY.md"
  - "code/proj-ext-mind-dream/docs/FORGETTING_CONTRACT.md"
  - "code/proj-ext-mind-dream/docs/LOCAL_SIGNAL_RESEARCH.md"
  - "code/proj-ext-mind-dream/docs/RETROSPECTIVE.md"
  - "code/proj-ext-mind-dream/docs/PITFALLS_REGISTER.md"
  - "code/proj-ext-mind-dream/docs/RED_LINES_COMPLETE.md"
  - "code/proj-ext-mind-dream/docs/FIRST_PRINCIPLES.md"
  - "code/proj-ext-mind-dream/docs/PROJECT_CHARTER.md"
  - "code/proj-ext-mind-dream/docs/INTEGRATION_MAP.md"
  - "code/proj-ext-mind-dream/docs/SEED_CORE_SPEC.md"
  - "code/proj-ext-mind-dream/evidence/formula_life_from_9808.json"
  - "code/proj-ext-mind-dream/evidence/formula_life_from_9744.json"
  - "code/proj-ext-mind-dream/evidence/formula_life_from_9680.json"
  - "code/proj-ext-mind-dream/evidence/audit_gap_9872_10639.json"
  - "code/proj-ext-mind-dream/evidence/local_pulse_from_9040.json"
  - "code/proj-ext-mind-dream/evidence/mixed_life_from_8400.json"
  - "code/proj-ext-mind-dream/evidence/local_practice_from_6976.json"
  - "code/proj-ext-mind-dream/evidence/local_action_from_2368.json"
  - "code/proj-ext-mind-dream/evidence/local_outcomes_from_4672.json"
  - "code/proj-ext-mind-dream/evidence/local_motor_from_1792.json"
  - "code/proj-ext-mind-dream/evidence/local_reaction_from_1216.json"
  - "code/proj-ext-mind-dream/evidence/local_contact_640_1216.json"
  - "code/proj-ext-mind-dream/evidence/local_birth_640.json"
  - "code/proj-ext-mind-dream/evidence/local_birth_resume64.json"
  - "code/proj-ext-mind-dream/seed/cell.eq"
  - "code/proj-ext-mind-dream/seed/core.py"
  - "code/proj-ext-mind-dream/seed/shell.py"
  - "code/proj-ext-mind-dream/seed/world.py"
  - "code/proj-ext-mind-dream/seed/contact.py"
  - "code/proj-ext-mind-dream/seed/kernel.py"
  - "code/proj-ext-mind-dream/scripts/world_live.py"
relations:
  - type: reused_in
    target: proj-ext-test
    evidence: "D:/试验/FINAL_ARCHITECTURE.md §1.2「保留的强证据：……幻梦 的『同一主体、真实后果回流、外壳不替主体作答』必须保留」"
---

## 是什么

`D:\幻梦` 是一个「从小种子长出的连续思维数字生命」项目与唯一活体存档仓库。**`README.md` 是唯一现行项目入口**（`README.md:5`、`AGENTS.md:1-5`）：它维护目标、红线、操作边界、本轮状态；`docs/`、`receipts/`、`evidence/`、`archive/` 里的旧计划/合同只供溯源，不是并行规范或执行授权（`README.md:195-204`）。口号（`README.md:3`）：**「一个核心，一生不断；我们给种子、身体和世界，不替它造脑。」** 从一个没有现成语言/数学能力的极小种子出发，让同一主体在经历中形成自己的知识、记忆组织、结构、算法与技能；目标是连续思维的数字生命，不是把现有模型包成会话工具；**当前没有证据表明目标已经实现**。

- 现行正式路径（`README.md:45`）：`scripts/world_live.py` → `work/life/subject.json`；`--birth` 只用于授权且无存档的首次出生，现有主体只续不覆盖；续跑沿同一存档、同一绑定教材与世界游标，检查时钟/完整保存端点/写锁，不重生、不改题顺序、不补跑已结算内容。旧 `mind_seed` CLI/教师、C16/C17 试验、冻结副本与旧 `work` 存档不是现行入口（`README.md:195-204`）。
- 顶层结构：`README.md`（40,419 B）、`AGENTS.md`（484 B）、`docs/`（25 文件）、`evidence/`（56 文件）、`receipts/`（64）、`seed/`（100）、`mind_seed/`（49，旧）、`scripts/`（60）、`tests/`（223）、`archive/`（1,208）、`work/`（65,180，13.57 GB）、`.git/`（1,143）、`.claude/`（379，含 worktrees）、`tmp/`（54）、`integrated_model.py` 等。
- **当前真实状态（重要）**：README 写的是 **9872 拍、16 个细胞、96 条非零连线**（`README.md:7-11`，最后正式回执 9808→9872 共 64 拍、80.07 s、三时钟 9872、`complete_checkpoint=true`、`source_commit=ffc3d84…`、`saved_sha256=46fbbfd3…de9652`、`equations_sha256=a54baab4…2d226`）。但 `evidence/audit_gap_9872_10639.json`（2026-11-29 事后核对，非逐拍回执，`capability_claim_allowed=false`）记录：唯一存档实际已到 **10639 拍**，tissue 为 **20 个细胞、151 条非零连线**，三时钟=10639；`README` 已过时。两记录差 **767 拍**，该段没有逐拍回执，不能作为学会或没学会的证据；但作为同一主体已发生的经历仍有效、不可重跑（`audit_gap_9872_10639.json` 的 `endpoint_discrepancy`、`does_this_stretch_count`、`what_is_unrecoverable`）。

## ★ 原理（它为什么这么做 / 机制是什么）

### 1. 唯一工作法（`README.md:45-48`）

- **唯一正式路径**：正式路径在仓库 `D:\幻梦` 的 `main` 上推进，不另设当前实现/版本分支/冻结人生/平行生命。
- **先对账再施工**：按「输入进入哪里 → 谁实际接触 → 活动怎样传 → 谁选择行动 → 真实后果回到谁 → 谁发起改变」追调用链；能从代码和旧记录推出的事不重复验证；有依据才改，规律一起根修。
- **一批变更一段生活**：文档/指导/审查授权不等于实施/测试/运行授权；不覆盖/回退/回滚/暂存/提交其他执行方的工作；只用明确路径暂存，禁 `git add .`；版本历史由 Git 承担，不复制仓库或 `core_v2/_old/_new`。
- **执行与回执对账**：启动不等于完成；到约定额度即停，不因成绩好坏追加，不以新生命换失败；中断记请求量/已保存终点/原因，只从最后完整点恢复；回执绑定源码、范围、资源、端点和原始输出。

### 2. 现行红线（`README.md:50-80`）

**谁做决定**：

| 角色 | 可以做 | 不可以做 |
|---|---|---|
| 人与种子律 | 给极简通用感受、学习、继承变异、生长/选择规律；给经历、真实压力、权限和资源 | 预装语言、算术、工具策略、等待、分工、组合/巩固、特定记忆架构；往器官塞正确动作或解题特征；外部手调 `tick/learn/rewrite` 编排主体 |
| 器官 | 用同一协议接入真实感觉、内部身体变化和动作回响 | 全身广播原始信号，替主体解释或发送正确答案；依器官名字给核心加专用智能分支 |
| 局部细胞 | 用实际接触、沿真连接传来的活动、自己的当前状态和参与后果，发起调整/分裂/连结/分化/保持/退出 | 按编号翻全身、读全局账或未接触的原始感觉；让中心挑完部位和改法才叫局部自主 |
| 整体与外壳 | 调度计算机会；汇总实际贡献，统一选择和执行一个授权动作；计量、记录与恢复 | 依全身平均误差发出生许可、替细胞补算答案、指派脑区，或用独立 planner/critic/reflection/memory agent/专家模型补能力 |

- **一个核心、一种器官协议、一条可恢复主循环、一个现实出口**：真实对外作用按「核心 → Gate/授权边界 → 器官 → 世界」；权限、风险、额度、连续性和原子恢复不能绕过；普通感觉不能取得授权；外壳不是第二个智能中心；对话/静默/重启/器官切换不清空主体；等待可停发声而不停止感知与内部活动，不能由调度器替主体判断轮到谁说话；不以续接存档声称已学等待/发言/理解/连续思维/意识，也不把永久冻结推理当生命周期（`README.md:61`）。
- **给地基，不给答案**（`README.md:63-71`）：
  - 统一的是关联层，不是编码层；各模态保留身份/顺序/空间结构，不平均/不扁平化/不让符号或码点饱和坍缩；通用学习是实际预测 → 真实误差 → 有界调整；地基须有远端、结构化信用，不能截成直接接触的一阶误差；保留输入相关直接读出贡献，不用置信度遮盖真实误差；预测「会发生什么」与价值「值得不值得」分开。
  - 可自改，不可自毁地基：自改学习律可增益，不能关闭现有 RTRL 地板或破坏性覆写已学参数；自改预测不能常数接管输入依赖；保留已参与部位资格迹与稳定身份；信用按真实操作/参数/部位结算，不用大类平均连坐；保能力下限，不把实现复杂度/探针规模/架构冻结为上限。
  - 生长是继承、变异和选择，不是累加节点：正式分裂是一母变双子（母 UID 结束，两新 UID 继承状态/可变程序，随后按不同接触与经历分化）；旧父留子出的记录不改记为新分裂；不用全身误差停滞门；同时保住真实后果改变下次提案、新自由度近似保功能/中性留用/分化、按真实压力与终身贡献淘汰、按参与痕迹区分迟到贡献、保护慢热前体与有实质工作或承载记忆的部件；中性漂移/新生容量与留存口径分开。
  - 开放七类成长：参数、连接、节点增删、记忆组织、内部表示、学习算法、整个计算结构都应由同一核心改变；记什么、怎样关联、检索、压缩和遗忘逐渐由核心形成；宿主缓冲或固定统计不是最终形态；不靠任意节点/边/容量帽替生长做决定，受真实机器/授权额度/安全预算约束；资源不足安全退化；有限遗忘记录损失、收回精度、失效证书或重证，不凭空增加确定性；一步同分布不等于全未来等价。
  - 试用不回滚生活，安全不做承重墙：内部可恢复改动在真实预算内上岗，由实际经历与局部后果结算；撤回结构不撤回已经历的生活/普通学习；内部短时数值反事实只用已取得经历算局部因果差，不行动/不形成存档/不算第二份成绩；中性保留不是变强；经验比较不是 `CERTIFIED`；安全壳保持最薄。
- **怎样教、怎样取证**（`README.md:73-80`）：像教一个人不像重置考卷；混合地向前经历变式，先基本语言与数量关系再组合泛化，检查学新是否冲掉旧能力；不分科重生、不反向注入、不反复回放旧题领奖、不用回声/答案提示冒充学习；**理论、实现、实绩、能力四笔账**；训练拟合/逐位误差/参数改变/结构个数/证书接纳/单测通过都不能代替整题表现；留出需零污染、近重复互斥并随世界校准；反复选参的数据不算独立终测；能力对照需强盲基线（文字可用适当 n-gram）、独立校验、保持/迁移，必要时看撤反馈与因果分离；缺可信对照或反事实不声称因果改善；历史冻结只解释当年学与不学的对照，不授权本轮建冻结人生；**不把受限装置判成主体上限**；阴性保留、撤回标明出处、原始回执不重写；先查已有解与适用条件；开工自检四问（信号只进真实接触处吗？改变由当事部位发起吗？拆掉辅助还能学和长吗？信用能按实际参与回到上游吗？）。

### 3. 事故教训与历史撤回（`README.md:82-90`、`docs/THEORY.md`）

| 事故/教训 | 现在的防法 |
|---|---|
| 2026-11-12 木偶：人手动调核、只准长节点，再用「计数 5、6」负结果判她不会 | 正式入口完整自主运行，人只给经历/后果/压力；受限测量不能判能力上限（`docs/PITFALLS_REGISTER.md`、`README.md:86`） |
| 2026-11-15 证明教堂：把字节一致/账本/证书/测试当目的，辅助成本反过来阻塞生活 | 白箱审种子律和测量；成长后组织看真实行为；外壳只守安全与恢复，不追全程透明（`docs/INCIDENT_2026-11-15_SCAFFOLDING_CATHEDRAL.md`） |
| 2026-11-16 承重墙：辅助层绑进每次学习和恢复，拆它使能力失败 | 加之前问「拆了还会学和长吗」；去依赖，不顺手拆掉远端信用等能力或真实恢复（`docs/INCIDENT_2026-11-16_SCAFFOLDING_CONSTITUTIVE.md`） |
| 造脑与假验收：手工拼能力、手塞信号、拟合骗判官、把错计数/旧结果当成功 | 拆教学装置后能力仍须在；核对实际动作/终止回执/正确分母/来源；旧世界数据/回声/训练缓冲不是新世界泛化（`README.md:89`、`docs/acceptance/…`） |

`docs/THEORY.md`（原文《幻》最终定义索引）：最终理论形式 **Θ_WF 2.0**（《幻.txt》第 24186–26076 行），最终工程方向（27642–28447 行）；原文按讨论展开，后面的明确纠正优先于早期命题；早期说法「从事实唯一推出面向所有未来任务的最坏遗憾目标」「对所有可计算世界无条件成功」「一步预测相同就安全合并一切记忆」「两安全端点足够」「全局权威状态必须是充分统计量」「通用表达与公平搜索就有实用时间 通用智能 保证」等均已被限定/撤回（`docs/THEORY.md:79-93`）。`docs/FORGETTING_CONTRACT.md` 规定遗忘/压缩合同：无损重编码须保持声明的未来目标/继续语义；`compact_state` 是原地操作非事务；`_plan_forgetting` 只定计划不改状态；诚实区分「no_rule」与回调失败、`met=False` 不等于未变化（`docs/FORGETTING_CONTRACT.md:7-74`）。

`docs/LOCAL_SIGNAL_RESEARCH.md`（2026-11-18，历史研究非回执）：对 1216 拍存档，若指令在 t 拍首次出现，走一条边最早 t+1 产生区别，经一个中间细胞最早 t+2，而作答截止在 t；因此即使长齐该路径也来不及传这次新指令；这是特定路径/布局的时序障碍，不否定其他布局、端口汇总、已有线索与探索（`LOCAL_SIGNAL_RESEARCH.md:1-13`）。`docs/RETROSPECTIVE.md` 总结旧三项目（培养皿/嵌合/逆熵）均未证智能，最值钱经验是「把没证明/失败/作废全部显式标出，禁止冒充」；并列出对当前完整模型仍缺的审计（提案可达性、能力测量、顿悟候选门、checkpoint 恢复≠连续性、脚手架可移除等）。

### 4. 细胞数值规律（`seed/cell.eq`、`README.md:38-42`）

- 每颗细胞保存自己的相位、上次活动时间、对下一次神经输入的预测；`d` 为本处感官加权输入，`p` 为上一拍活动邻居沿入边传来的加权电压；相位先加 `0.75 + 0.25·|tanh(d)|`，再受 `0.5·|tanh(p)|` 推；`due_time + push ≥ 1` 时活动；由邻居提前触发时相位归零，自身到点保留超出相位；分裂时两子细胞继承母预测参数并各取新起始相位（这些常数是本次实现参数，`README.md:40`）。
- 活动时出生规律合成自身旧状态、偏置、本处输入与神经线到达状态得新电压；可变程序也可发出自己的状态/动作；休息时保留状态与学习痕迹；膜电压共读已送达信号，随后发布结果。
- 收到下一次神经输入时用实际值修正预测；断线后旧预测失效；接触动作端的细胞可发声、探索或保持安静；只用同处能感觉到的目标比较动作；发声造成文字位移沿器官返回；只剩末字且发声时后果标缺测（`README.md:41-42`）。
- 目标（字节世界，`README.md:30`）：推进数据流。有后续字节的拍上，沉默走 1 格、发对走 2 格、发错停住；发声开关可体验三种结果；八根输出线只在真正发声时体验整个字节结果；身体作答时运动端只体验本次移动实际结果。输出与下一次实际到达的八根线每相符一位，「相关程度」+0.25，静默取零；下一字节缺席则缺测（`README.md:26`）。
- 动作学习（自 9808 拍，`README.md:28`）：同一器官把实际动作引起的结果沿对应输出口送回；醒着的细胞独立抽到动作并发出后，用当时自身电压和实际结果更新对动作的预测；下次自主出手时，在自己试过的动作中，另一种动作预计结果更接近目标才改选，平分沿用原动作；探索率随最少尝试次数下降：`explore_rate(birth_rate, least_tried)=birth_rate/(1+least_tried)**0.5`（`cell.eq:23`）。

## ★ 怎么实现（方法、命令、参数、阈值）

### 1. 入口与运行边界

- `python -m scripts.world_live --corpus-bytes 1024` 读取接下来 1024 字节，多批次共享同一主体；加 `--ask "你叫什么？" --reply-beats 64` 在该段后送入提问，给 64 拍自主回应时间；答话期间教材游标暂停，回执保存实际发出的原始字节及探索来源（`README.md:24`）。
- 段级运行记录：`640 → 1216`（+576）、`1216 → 1792`（+576）、`1792 → 2368`（+576）、`2368 → 4672`（+2304）、`4672 → 6976`（+2304）、`6976 → 8400`（预先安排 1424：补完 6 题后 48 简单练习 + 192 组合题）、`8400 → 9040`（+640 混合生活）、`9040 → 9680`（+640，源码 `debde86`）、`9680 → 9744`（+64）、`9744 → 9808`（+64）、`9808 → 9872`（+64）。各段源 commit 与存档 SHA 记在 `README.md:93-193` 与原回执；`audit_gap_9872_10639.json` 另记 9872→10639（+767，非正式回执）。
- 存档与回执：`evidence/formula_life_from_9808.json` 字段含 `status=completed`、`requested_steps=64`、`start_step=9808`、`saved_step=9872`、`actual_delta`、`growth_at_save`、`tissue_start/tissue_at_save`、`reaction_queries[11]`、`practice_queries[0]`、`text_choices_step_next_offset_emission[64]`、`action_return_beats[64]`、`growth_events[14]`、`opposite_instructions`、`legacy_opposite_instructions`、`identity_changes[0]`、`wall_seconds=80.07`、`capacity_claim_allowed=false`、`complete_checkpoint=true`、`source_commit=ffc3d84…`、`start_sha256=2f755a6d…a7616`、`saved_sha256=46fbbfd3…de9652`、`equations_sha256=a54baab4…2d226`、`numba_threads=4`、`end_clocks=[9872,9872,9872]`。

### 2. 细胞方程全文（`seed/cell.eq`，33 行）

```text
due(phase, d) = phase + (0.75 + 0.25 * abs(tanh(d)))
excitation(p) = 0.5 * abs(tanh(p))
fires(due_time, push) = due_time + push >= 1
next_phase(due_time, push, active) = max(0, due_time - 1) if active else due_time + push
membrane(bias, decay, x, s, d, gate) = bias + decay * x + s + d + gate * x
voltage(active, drive, x) = tanh(drive) if active else x
voltage_slope(x) = 1 - x ** 2
forecast(bias, gain, x) = tanh(bias + gain * x)
error(observed, expected) = observed - expected
nerve_step(error, rate, limit, prior_x) = rate * max(-limit, min(limit, error)) / (1 + prior_x ** 2)
adjust(parameter, step, feature, bound) = max(-bound, min(bound, parameter + step * feature))
credit(error, gain, boost, squared_feature_norm) = boost * gain * error / squared_feature_norm
plasticity(pmin, c0, history, reopen, pressure) = min(1, pmin + (1 - pmin) * (c0 / (history + c0) + reopen * pressure))
mean_update(old, new, rate) = (1 - rate) * old + rate * new
effect(offset, weight, x) = offset + weight * (1 + x)
return_correction(observed, forecast, squared_norm, rate) = rate * (observed - forecast) / squared_norm
explore_rate(birth_rate, least_tried) = birth_rate / (1 + least_tried) ** 0.5
choice(options, goals, base, slopes, gain) = options[argmin(total(abs(goals[:, None] - tanh_array(gain[:, None] * (base[:, None] + slopes[:, None] * options))), axis=0))]
initiative(signal, exploration) = exploration + (1 - exploration) * signal / (1 + signal)
verdict(improvement, tolerance) = int(improvement > tolerance) - int(improvement < -tolerance)
retire(sign, free_capacity, drift, missing, grace_expired) = sign < 0 or (sign == 0 and (not free_capacity or drift or missing or grace_expired))
share(weight, senders) = weight / senders
daughter_phase(parent_phase, local_offset) = (parent_phase + local_offset) % 1
```

（`choice` 的 `argmin(...)` 一行按原文抄录；完整 33 行见 `code/proj-ext-mind-dream/seed/cell.eq`。）

### 3. 关键实现文件（已复制）

`code/proj-ext-mind-dream/seed/core.py`（242,608 B，核心）、`shell.py`（10,048 B，生活外壳）、`world.py`（25,050 B，世界/器官）、`contact.py`（2,499 B，实际接触限制）、`kernel.py`（6,418 B）、`scripts/world_live.py`（28,257 B，正式入口）、`seed/cell.eq`。其余：`seed/{experience,credit_integration,growth_policy,machine,oracle,organ,persist,program_credit,seat,wide,write_trial}=` 等、`mind_seed/`（旧 CLI/运行时，仅历史）、`tests/` 与 `seed/tests/`（18 个测试文件）、`scripts/verify_seed_rules.py`（30,429 B）等**未进库**。

### 4. 事后审计对账（`evidence/audit_gap_9872_10639.json`）

- 制作：2026-11-29，Claude 事后只读核对，**不是正式生活逐拍回执**；未续跑、未写/覆盖存档、未改 README/旧回执/已跟踪文件、未暂存或提交。
- 端点差：`readme_says {step:9872, cells:16, nonzero_edges:96}` vs `save_says {step:10639, cells:20, nonzero_edges:151}`，`gap_beats=767`；三时钟 save/core_step_index/neural_clock/organ_clock 均=10639；存档 `work/life/subject.json` 大小 402,813,004 B、SHA-256 `36c25970b9089a4502fcf05c31e114e2733585fbacb8fedda33f64e112ad3d11`、`created 2026-11-20 20:20:32`、`last_modified 2026-11-20 20:20:54`、`complete_flag=true`、`pending_heartbeat=false`。
- 767 拍增长：4 次分裂：9944 `184→251,252`、10320 `98→279,280`、10456 `183→303,304`、10544 `33→335,336`；细胞 16→20（退出 33,98,183,184，新进 8 个）；非零连线 96→151（净 +55：9872 时 96 对中 60 对仍在、36 对消失；新增 91 对全部至少一端是新细胞，没有一对是主动接线；36 对消失中 34 对至少一端是已结束母细胞，另 2 对是仍在细胞 (114,136)、(114,159) 由 114 发起、仍在试用中的两次断线撤掉）。
- 主动接线试用 18→18（新增 0；91 条新连线全部来自分裂时子细胞继承母细胞连线）；局部发起尝试 1155→1240（+85）、accepted 608→656（+48）；add_node 家族 17→21，connect 18→18；存档遗留 6 项 probation（最早 10640 到期）、3 项延迟信用（2 项已因边被删失效、1 项有效）。
- 行为残留：stream_emissions 234（终生存档累计 2757 次发声、7882 个静默拍）；能对应到逐拍记录的 119 拍（约 15.5%）中发声 25 次，整字节命中 **0**；作答期 10616–10639 共 24 拍有记录（10608–10615 无记录），仅 1 次发声（10637 发出字节 11010110=214，10638 自听回声一致，来源未查明）；17 条核心自留的近期身体作答记录全来自随机探索（左 6/右 6/静 5；结果 +1 有 10、0 有 5、−1 有 2）；`learned_expectations`：223 号发声开/关预期相关程度约 0（各体验 33/41 次），114 号 world.act 左/右预期约 −0.89（各体验 8/12 次），静为 0（8 次）。**不足以支持「学会了什么」或「没学会」**。
- 不可恢复项：该段逐拍回执（每拍预测字节/实际发出/吻合程度/探索来源）、访客说了什么、主体在回应期前 8 拍（10608–10615）做了什么、运行命令/运行人/线程数/耗时、开始时是否有别的调用（中间保存被覆盖）。`does_this_stretch_count`：作为主体已发生的生活算（不应重跑，下次只能从 10639 续）；作为学会了/没学会的证据不算；README 已过时。另更正早前说法：该段起点已读 7371（不是 8058）、终点 8058，新读 687 字节。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 原始理论：`docs/theory/幻.txt`（433,757 B，28,447 行，SHA-256 `40d69124…134fcbacb`，来源 `C:\Users\<user>\Desktop\幻.txt` 原样收入）；`docs/THEORY.md` 固定其最终 Θ_WF 2.0 与撤回边界。
- 内部规范/研究：`docs/SEED_CORE_SPEC.md`、`docs/FORGETTING_CONTRACT.md`、`docs/PROJECT_CHARTER.md`、`docs/RED_LINES_COMPLETE.md`、`docs/FIRST_PRINCIPLES.md`、`docs/LOCAL_SIGNAL_RESEARCH.md`、`docs/RETROSPECTIVE.md`、`docs/INTEGRATION_MAP.md`、`docs/PITFALLS_REGISTER.md`、`seed/cell.eq`、`seed/core.py`。
- 外部生物参照（仅作类比，不是已独立核验的定理；`docs/LOCAL_SIGNAL_RESEARCH.md:20-25` 列出）：Kagan 等 Neuron 2022（DOI 10.1016/j.neuron.2022.09.001，培养神经元网络活动推动挡板，击中/落空改变后续刺激）、Attinger 等 Cell 2017（PubMed 28602353，视皮层运动—视觉匹配反应依赖此前耦合）、Holtmaat 等 Nature 2006（PubMed 16791195，改变胡须输入后树突棘稳定性变化）、Korotkevich 等 Dev Cell 2017（PMC5300053，分裂后位置/邻接影响子细胞命运）。另 `README.md:105` 另列 Holtmaat 等 Nature 2006 DOI 10.1038/nature04783、Yagishita 等 Science 2014 DOI 10.1126/science.1255514（奖励/时序与突触留存）。
- 旧项目经验：`docs/RETROSPECTIVE.md:18-51` 记老项目（培养皿/嵌合/逆熵）与知识库教训（RTRL 远端信用、评估器风险面、局部误差等）；这些是内部历史索引，未逐条回原项目复核。

## ★ 完成了什么（状态 + 可复算读数）

**总体判定：目标尚未实现；有真实生活轨迹与结构变化，但未测到稳定按指令行动或文字理解（`README.md:3,133,150,183,191`）。** 以下是已记录端点与读数（均来自 README 摘要与已复制回执；原始逐题回执多数已复制）。

| 端点 | 细胞/连线/结构 | 行为与文字读数 | 出处 |
|---|---|---|---|
| 640 → 1216（+576） | 4 细胞、1 条自环、0 跨细胞线；3 次一母双子：704 `0→5,6`、928 `5→9,10`、1072 `10→14,15` | 左右正确 71/144（左 33、右 111）；同线索反指令 71 对中 19 对换边、9 对两次都对；两次均非出生探索的 26 对仅 1 对两对；文字 182 次发声，2 次加速、180 次停顿 | `README.md:93-97`、`evidence/local_contact_640_1216.json` |
| 1216 → 1792（+576） | 4→7 细胞（1408 `15→20,21`、1520 `6→24,25`、1744 `24→32,33`；14 号 1496 退出、1561 恢复原身份）；1 自环→10 非零线（3 自环、7 跨细胞），主动接线试用 2 次 | 新时序 91 题：50 对/36 错/5 没动（可见 15/15/2、短干扰 17/12/2、长干扰 18/9/1）；37 次作答前移动均出生随机探索；反指令 45 对中 13 对换边、9 对两次都对，排除探索后剩 6 对 0 对全对；发声 175 次（2 加速、173 停顿） | `README.md:117-135`、`evidence/local_reaction_from_1216.json` |
| 1792 → 2368（+576） | 7 细胞身份连贯；接线试用 5 次；神经边 10→15 | 95 题：作答 34 对/47 错/14 未动；两拍均排除探索 12 对/16 错；反指令 46 对中 10 对换边、2 对两次都对，都排除探索后 4 对中换边 0 对；指令及时到达动作口 0/95、未知 0；文字发声 128 次（128 停顿、0 加速） | `evidence/local_motor_from_1792.json`、`README.md:139-156` |
| 2368 → 4672（+2304） | 第 2896 拍 32 号产生 `32→21` 候选并进试用；第 2898 拍首次有题沿线及时抵达动作端；385 题中及时可达 284、来不及 99、未知 2；作答运动细胞在 370/385 时刻 |△活动|>0.99；文字发声 587 次（3 加速） | 存档 SHA `ee60fa94…b651f794` | `evidence/local_action_from_2368.json`、`README.md:159-165` |
| 4672 → 6976（+2304） | 同主体 6976 拍；指令及时可达 379 题、未知 4；存档 SHA `ea6cecf0…6407c1df2` | 383 题：132 对/186 错/65 未动；两拍自主前半 28/72、后半 25/77；反指令配对前半 0/13、后半 0/15 双对；发声 545 次（2 加速） | `evidence/local_outcomes_from_4672.json`、`README.md:167-170` |
| 6976 → 8400（+1424） | 第 8048 拍 78→159,160；细胞 13→13、非零线 66→65；75 次结束试用多为两侧同动作、2 次分歧两命中皆 0，终按固定动作预测差结算 | 练习 48 道：主体答对 18/48（自主 16 题中 8 对）；撤去练习后 96 原难度题：38 对/47 错/11 未动；两拍自主 30 题对 14；反指令 5 对自主中 1 对换边、0 对两对；96 次作答同一运动细胞状态均 −1、初始动作均左，30 道自主中后果预测改选右 27 次/保持左 3 次；发声 345 次（2 加速） | `evidence/local_practice_from_6976.json`、`README.md:175-188` |
| 8400 → 9040（+640） | 两次分裂（8408、8968），13→15 细胞、65→83 非零连线；40 次局部变化进试用、37 次结束，无新行为延期、无初次试用结算为有益 | 混合生活（中文对话/陈述/阿拉伯数字算式等）：教材游标 6230→6750，520 静默、120 发声停顿；`4-4=0`、`4*4=16` 三答案数字前均沉默；身体行动 38 对/56 错/13 未动，两拍非探索 43 次中 19 对 | `evidence/mixed_life_from_8400.json`、`README.md:189-193` |
| 9040 → 9680（+640） | 15→16 细胞、83→98 非零连线；640 拍中 108 拍只有部分细胞活动 | 文字推进 465 字节；175 次发声命中 0 次；两拍都自主的 71 题答对 34 | `evidence/local_pulse_from_9040.json`、`README.md:15` |
| 9680 → 9744（+64） | 16 细胞、98 非零连线（同前） | 发声 8 次、整字节命中 0；身体作答 11 次全向左、答对 5 | `evidence/formula_life_from_9744.json`、`README.md:13` |
| 9744 → 9808（+64） | 16 细胞、98 非零连线（同前） | 发声 14 次、命中 0；10 次身体作答全向左、答对 5 | `evidence/formula_life_from_9808.json`、`README.md:11` |
| 9808 → 9872（+64，80.07 s，4 workers） | 16 细胞、96 非零连线（净 −2）；growth_at_save：nodes16/edges96/rewrites545/attempts1155/accepted608/试用5；identity_changes 0；三时钟 9872；源码 `ffc3d84` | 9 颗细胞收到 72 条动作反馈（发声开关 29、八线 40、身体作答 3）；发声 14 次全探索、整字节命中 0；身体作答两次向右+一次静止来自探索，其余 8 次自主向左；新学动作预期改选 0 次；实际位移 consumed 50 B（accelerations 0、stalls 14、emits 14）；11 条 reaction_queries 中 3 条 nonexplored、8 条非探索 | `evidence/formula_life_from_9808.json`、`README.md:7-11` |
| 9872 → 10639（+767，**无逐拍回执**） | 20 细胞、151 非零连线；4 次分裂、8 新 UID；主动接线新增 0；六时钟/三时钟均 10639；保存于 2026-11-20 20:20；README 仍=9872 → 已过时 | 234 次发声全部无法逐拍对账；能对应的 119 拍中 25 次发声整字节命中 0；17 条近期作答记录全来自探索（不能说明学会/未学会） | `evidence/audit_gap_9872_10639.json` |

**本卡抢救产物（2026-12-18 实测）**：`code/proj-ext-mind-dream/` 共 **33 文件 / 1,964,090 B**（12 篇 md 245,950 B + 14 份 evidence JSON 1,400,821 B + 7 个源码/规则文件 317,319 B；另加 manifest）；逐文件 SHA-256 与原件一致 0 mismatch。所有复制均只读原目录；未修改源目录/README/存档。

## 到哪一步（事实层）

- 2026-12-18 PowerShell 实测：`D:\幻梦` **68,554 文件 / 3,002 目录 / 14,714,785,280 B（13.70 GB）**；顶层 mtime 2026-12-13 02:39（含 `.claude/worktrees` 等未跟踪物；非 README 修改时间——README mtime 2026-11-20 20:13:29，大小 40,419 B）。
- 顶层目录明细：`work` 65,180 / 14,566,122,925 B（13.57 GB）；`archive` 1,208 / 110,854,430 B（0.10 GB）；`.claude` 379 / 9,653,758 B（含 worktrees）；`.git` 1,143 / 10,509,014 B；`tmp` 54 / 5,687,280 B；`tests` 223 / 3,822,695 B；`mind_seed` 49 / 1,866,840 B；`evidence` 56 / 1,800,161 B；`seed` 100 / 1,756,919 B；`receipts` 64 / 418,810 B；`docs` 25 / 1,011,665 B；`scripts` 60 / 997,737 B；`archive`；`.pytest_cache` 5；`__pycache__` 2。
- Git：HEAD `a2c574371153ecb5d0bcb97dd44cfa16bb236523`（短 `a2c5743`，2026-11-20 20:13:29 +0800，提交说明「在同一主体上贯通连续语料、本地动作学习和真实提问回应」），前序 `d794493`（到 9872 拍的逐口反馈）、`ffc3d84`（让实际出手细胞用局部动作后果调整下次选择）等；`git status --short` 显示 README/AGENTS/core.py/formula_life_from_9808.json 无已跟踪修改，另有大量未跟踪文件（`.claude/`、`archive/`、`evidence/audit_gap_9872_10639.json`、`evidence/repair_20261117/*`、`integrated_model.py`、`scripts/{diagnose_*,history_limits,profile_*,train_continuous,train_lean}.py`、`tests/*`、`tmp/` 等）。**本卡未提交、未暂存、未修改任何源文件。**
- `work/life/subject.json` 实测存在，大小 402,813,004 B，mtime 2026-11-20 20:20:54（未写入、未打开改内容）。审计记录（11-29 制作）给出其 SHA-256 `36c25970…3d11`、锁文件 `work/life/subject.lock` 自 2026-11-18 18:50:07 起 0 字节未变、`work/life` 无 leftover temp files。
- 已抢救：`code/proj-ext-mind-dream/` 34 文件（含 manifest）/ 1,964,090 B（不含 manifest）；源目录仍完整（未删未移）。
- 来源：目录/字节计数为本次实测；状态/历史/读数来自 `README.md`、`AGENTS.md`、`docs/*`、`evidence/formula_life_from_9808.json`、`evidence/audit_gap_9872_10639.json`、`seed/cell.eq` 与 git 查询。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

1. **只读复原认识**：读 `code/proj-ext-mind-dream/README.md` 全文（唯一入口）→ `AGENTS.md` → `docs/THEORY.md` → `docs/LOCAL_SIGNAL_RESEARCH.md` → `docs/RETROSPECTIVE.md` → `docs/FORGETTING_CONTRACT.md` → `seed/cell.eq`，再读 `evidence/formula_life_from_9808.json` 与 `audit_gap_9872_10639.json`。这套足以说明：目标/红线、细胞方程、最近正式段读数、9872→10639 差异与证据边界。
2. **复算细胞动力学**：把 `cell.eq` 中各函数翻译为标量/向量代码（`due`、`excitation`、`fires`、`next_phase`、`membrane`、`voltage`、`forecast`、`nerve_step`、`adjust`、`credit`、`plasticity`、`effect`、`return_correction`、`explore_rate`、`choice`、`initiative`、`verdict`、`retire`、`share`、`daughter_phase`），用回执中记录的 `phase`/`x`/`d`/`s` 等即可对拍单拍；本卡未运行这些方程，只抄录原文。
3. **重建运行环境**：Python 3.10（路径显示 pycache cpython-310；`numba_threads=4` 表明用 Numba）；现行入口 `python -m scripts.world_live --corpus-bytes 1024`（`README.md:24`）→ `work/life/subject.json`。所需文件在源目录 `seed/`、`scripts/`、`world`/绑定教材等；库内只存 `seed/core.py` 等 6 个核心文件与 `scripts/world_live.py`，其余 `seed/*.py`、tests、绑定语料/旧 world 存档未进库，**不能离线直接重跑**。
4. **恢复唯一主体**：只能用原 `work/life/subject.json`（402,813,004 B）从 10639 续；本库未复制该 402 MB 存档与配套 world/绑定教材，无法据本卡重建同一主体。禁止用「新出生」伪装恢复；`README.md:45,197`、`audit_gap_9872_10639.json`（`does_this_stretch_count`）。
5. **对账**：若要复核 9872→10639 的数字，使用 `code/proj-ext-mind-dream/evidence/audit_gap_9872_10639.json` 的字段（`endpoint_discrepancy`、`growth`、`behaviour_that_can_still_be_read`、`what_is_unrecoverable`）；该审计自身声明不是逐拍回执且 `capability_claim_allowed=false`。

## 关键代码（自足性要求，SCHEMA §8）

- 细胞出生/学习方程全文已内联在「怎么实现 §2」；完整 33 行文件在 `code/proj-ext-mind-dream/seed/cell.eq`。
- 核心实现：`code/proj-ext-mind-dream/seed/core.py`（242,608 B，逐字复制）；外壳/世界/接触/内核：`seed/shell.py`、`seed/world.py`、`seed/contact.py`、`seed/kernel.py`；正式入口：`scripts/world_live.py`。
- 关键不变量（据 README 与方程）：
  - 活动阈值：`due(phase,d) + excitation(p) >= 1` 触发；提前被邻居触发相位归零，自身到点保留超出相位；分裂两子继承预测参数并重取起始相位。
  - 预测修正：`forecast(bias,gain,x)=tanh(bias+gain*x)`；`nerve_step` 含 `max(-limit,min(limit,error))/(1+prior_x**2)`；`credit` 按平方特征范数归一分摊；`plasticity` 随 history 衰减、可被 reopen/pressure 恢复；`initiative` 随带符号 signal 增探索。
  - 动作比较：`effect(offset,weight,x)=offset+weight*(1+x)`；`choice` 取使 `|goals − tanh(gain·(base+slopes·options))|` 总和最小者，平分取首项；`return_correction` 用真实结果修正动作偏移。
  - 留存：`retire` 当符号为负，或零收益且无空位/漂移/缺测/宽限过期时退出；`share(weight,senders)=weight/senders`。
- 回执字段样例（`formula_life_from_9808.json` 顶层键）：`status, requested_steps, start_step, saved_step, net_steps, actual_delta, growth_at_save, tissue_start, tissue_at_save, reaction_start_batch, first_scored_reaction_query, instruction_reachability_scope, local_pulses_step_workers_uids_roster_size, reaction_queries, nonexplored_relations, practice_queries, text_choices_step_next_offset_emission, action_return_beats, growth_events, opposite_instructions, legacy_opposite_instructions, identity_changes, wall_seconds, failure, save_path, capability_claim_allowed, source_commit, start_sha256, saved_sha256, equations_sha256, end_clocks, complete_checkpoint, numba_threads`。原文在 `code/proj-ext-mind-dream/evidence/formula_life_from_9808.json`。

## 坑与教训

- **唯一入口也会过时，必须回执/存档对账**：README 最新正式回执止于 9872，但实际存档 10639；审计 11-29 记录差 767 拍无逐拍回执（`audit_gap_9872_10639.json`）。因此既不能按 README 说「现在只有 9872」，也不能拿 10639 段做能力证据；引用必须标清时点与口径（`README.md:5`、审计 `does_this_stretch_count`）。
- **同一主体不可重来**：现有主体只续不覆盖、不重生、不补跑、不改题序；历史冻结只解释当年对照，不授权建冻结人生（`README.md:45,75,197`）。把恢复/续跑/新出生当「继续」或「重学」是治理错误。
- **不要把辅助层做成承重墙/第二智能中心**：木偶事故、证明教堂、承重墙、造脑与假验收四条（`README.md:84-89`）；外壳不替主体作答、不按器官名字加专用分支、不用 planner/critic/reflection/memory agent/专家模型补能力（`README.md:54-61`）。
- **结构变化/发声/分裂 ≠ 会做**：1216→1792 有发声 175 次但 0 理解证据；9872 段 16 细胞 96 线但 14 次发声 0 命中、改选 0 次；10639 段 4 次分裂/91 新连线全部来自继承、主动接线 0、记录中整字节命中 0。读数必须区分探索 vs 程序、继承 vs 主动接线、结构数 vs 能力（README 各段与审计 `growth`）。
- **测量口径与证据完整级别**：`audit_gap` 明说 767 拍是「已发生的生活、不是学习证据」；只有逐题/逐拍回执才能支持行为主张；缺回执即 `what_is_unrecoverable`。不能把 `capability_claim_allowed=false` 的回执冒充能力验收。
- **原始理论/合同历史不是现行授权**：README 的档案页标题「当前/正式/下一步」都是落笔当时口径，旧 `mind_seed` CLI/教师、C16/C17、冻结副本只供溯源，不重调用（`README.md:197-204`）。
- **官方引用**：`docs/THEORY.md` 明确原文同一「最终」标题后仍可能有纠正，后面的明确纠正优先于被纠正的早期命题；引用原文必须带行号与最终段落。

## 待办 / 可清理项

- 不建议清理：`deletion_readiness: keep`。唯一主体存档（`work/life/subject.json` 402,813,004 B，SHA 36c25970…3d11）与 `work/` 13.57 GB、`.git` 历史、回执原件是唯一副本；`D:\研究\00-…:232` 也记「别动 D:\幻梦 及其 README」。**不列入清理候选**。
- 若要继续研究/维护（需负责人明确授权）：① 先读 README 与审计，从 10639 续而不覆盖/不重生；② 用只读脚本核当前 save 与审计哈希是否仍一致；③ README 端点 9872 已过时（审计建议更新 README，但本次整理未改任何源文件）；④ 对 10639 之后未测的能力门（按指令行动、文字理解、保持/迁移）另立预注册独立终测，不以 767 拍无回执段或旧段探索数据背书。
- 知识库侧若今后要求「删源也能重建运行」：本仓已发布完整文本抢救件（README/AGENTS/docs 全量含 `STATUS.md`、`SEED_CORE_SPEC.md`、`theory/幻.txt`、seed/ 源码、scripts/、tests/、回执）；402 MB 唯一主体存档因体积超限未随本仓发布，留在私有库。

## 2026-12-24 更新：原目录主体已删，唯一存档在 assets（实测）

**上面正文与待办里「源目录仍完整」「存档仍应留在原位」的说法已过时。**2026-12-24 复核：

- `D:\幻梦` 只剩 `work\presence_closure\`（pytest_receipt_measurement 182 文件 9,435,633 B + pytest_run_1 652 文件 25,832,137 B，共 834 文件 / 35,267,770 B）。这些是 presence 引擎的 pytest 检查点/回执残留（checkpoint JSON schema 1/2/3、bounded-register/1 执行器、port.characters 器官），**不是 10639 拍细胞主体**。README/AGENTS/seed/docs/evidence/.git 全部已不在原处。
- **唯一活体存档（402,813,004 B）留在私有库，未随本仓发布**（体积超限）。SHA-256 = `36c25970b9089a4502fcf05c31e114e2733585fbacb8fedda33f64e112ad3d11`，与审计记录一致。12-18 台账 §7 记「活体存档 384.2 MB 已保存到私有库 assets；其余 work 原始树删」。
- 文本抢救件在 `code/proj-ext-mind-dream/`（33 文件 1.96 MB：README/AGENTS/10 docs/14 回执/7 源码规则）。**未入库即永久失去**的清单见 12-18 台账 §7 与本卡 what_would_be_lost（.git 历史与 work 13.56 GB 原始树——删除发生在建卡之后；docs/seed/tests 的文本件其后已补入 code 抢救件并随本仓发布）。
- **续命路径**：只能从私有库的 402 MB 主体存档恢复（复制回运行目录后续跑，禁新生/重放）；本仓不含该存档与绑定教材，**离线不能直接重跑**（正文「怎么重新做出来」§3 的判断仍成立）。
- `deletion_readiness` 维持 keep 的语义改为：**私有库主体存档与本仓 code 抢救件不可删**；原目录残留（35 MB pytest 产物）无主体价值，是否清理由负责人定（本卡不代开 cleanup_candidate）。
- what_would_be_lost 原文按「若现在删 D:\幻梦」写；现在应读作「已在 12-18~23 间的删除中失去」，其中唯一存档一项已被 assets 保下。
