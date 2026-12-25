# 小梦项目施工表

> **唯一项目进度来源。**
>
> 本文件只记录任务顺序、当前 WIP、完成标准和当前状态；不承担架构设计说明。所有架构定义只允许出现在 `docs/BRAIN3_ARCHITECTURE.md`。
>
> **WIP = 1。禁止自行增加、合并、跳过、重排任务。每完成一个任务：先更新本表，再提交 Git；提交完成后才能开始下一项。**

## 永久施工规则

1. 项目表是唯一进度来源。禁止自行增加、合并、跳过、重排任务。
2. 一个东西只能有一个版本、一个名字、一份实现。
3. 版本由 Git 管；代码、文件名、模块名禁止 `_old`、`_new`、`v2`、`latest` 等版本后缀。
4. 修改直接覆盖唯一源文件；不建副本、不建备份。
5. 同一概念只允许一个名字；禁止同义别名和局部重命名。
6. 问题改源头定义；禁止在调用处加兼容分支或补丁绕过。
7. 逻辑和代码都正确仍出问题时，停止测试，回到设计层处理。
8. 能通过读代码确定的问题，不用反复运行测试代替阅读。
9. 每次只推进一个任务，WIP=1。
10. 验证只做一次；不过就修，过了就停。
11. 子代理产出必须读 diff 验收，不能只看退出码；两次不合格由主代理亲自完成。
12. 核心、复杂、关键路径由主代理直接处理。
13. 发现重复实现、版本后缀、同义别名：立即停止当前修改，列清单，选唯一，删除其余，全局替换引用，编译一次，测试一次。
14. 主线始终保持一个可运行绿色提交。
15. 禁止把“探索、对比、再验证”当作产出。
16. 同一问题禁止反复打转超过 30 分钟。
17. 每个工作日必须推进当前任务。
18. 开始下一任务前必须更新本表并提交 Git。
19. 只有触发升级条件才停下来询问；其余按本表自主推进到完成。
20. 全部完成标准满足后任务才可标记完成。

### 升级条件

只有以下情况才需要停下来询问：

- 迁移唯一 checkpoint 会丢失当前 4096D 权重、Adam、RNG、cursor 或训练身份；
- 发现两个实现各自承载无法合并且都被真实主线依赖的不同必要语义；
- Git 初始化位置会不可避免地纳入与小梦无关的大型目录；
- 需要删除用户唯一保有、且 Git/现有 checkpoint 中不可重建的数据。

## 唯一权威入口

| 概念 | 唯一名称 / 路径 | 说明 |
|---|---|---|
| 项目 | 小梦 Brain3 | 一个项目，不再维护并列“融合项目”主线 |
| 模型实现 | `brain3.block_lm.Brain3BlockLM` | 唯一认知核心 F |
| 运行入口 | `brain3.load_current()` | 文字 / RGB / PCM 共用 |
| 当前模型状态 | `checkpoints/brain3.pt` | 唯一可加载、可续训模型 checkpoint；训练保存直接更新它 |
| 训练入口 | `train_current.ps1` | 所有训练阶段最终都从这一入口调度 |
| 设计文档 | `docs/BRAIN3_ARCHITECTURE.md` | 唯一设计定义 |
| 施工表 | `docs/PROJECT_ROADMAP.md` | 本文件，唯一任务/进度来源 |
| 版本系统 | Git | 源码和文档历史只由 Git 管 |

## 当前现场状态（2026-10-28）

- **唯一 WIP：Brain3/小梦主线收口与语言基础形成实验。** 共享 F 注意力数学、正式记忆字段链和本地 Teach 持久化边界已沿唯一源头收紧；现有 22 条历史教学记录之后，又在同一 F 上完成第 23、24、25 条连续物体-位置语言经历。三课都完成真实参数更新和 Memory 提交；课前自由尝试从 `+` 变成重复标点，但不同问法的自由回忆仍输出“说的…”循环。下一阶段按共同情境、轮流互动、跨情境关系组合和事件间隔组织少量连续经历，再以不同题面做自由回忆和迁移观察；不再复用原 15 题基线。正式 Unified 仍受硬件准入阻断，本轮不启动正式训练。
- **本地资产已恢复并锁定唯一入口：** `checkpoints/brain3.pt`、`tools/tokenizer_128k.json`、`data/unified/train_with_cot.jsonl`、`data/unified/complete_span_train.jsonl`、`corpus_batches/foundation_fourdomain_clean_20261019/train_blocks.npy`。大权重、回放和 tokenizer 保留在本地，不进入 Git；训练代码只使用表中这些路径，避免重复实现和重复数据入口。
- **记忆课程已按保守完整历史重建：** 2,828 行、99,283 个事件、48,327 个监督目标、2,828 个完整历史 span，最长 54 事件；SHA256 为 `c85a9ce7af6074c96800e6ff2f961765ff7a5ff087e843b65be8326d1556dcaf`。所有自动 span 标记为 `conservative_full_history`，不伪称因果必要性已经逐条标注。
- **冻结行为题库：** `eval/entity_holdout.json` 含 24 道 probe、36 个 timeline 事件、6 个 session，由代理手工撰写，未获独立人类语义认证；训练禁止、不得挑 checkpoint。关系、集合、日期时间仅字面条件满足时返回 `semantic_review_required`，不自动记为语义通过；数值/范围通过也只代表声明结构规则。
- **当前准入状态以 `docs/LOCAL_TRAINING_READINESS.json` 为准，执行入口再次核对：** 历史 `docs/CHECKPOINT_BASELINE_METADATA.json` 和旧 readiness 保留“修复前失败基线”的原义，不覆盖当前唯一 checkpoint。当前 `checkpoints/brain3.pt` 为约 6.87 GB、`global_step=2,120,179`、`seen_tokens=8,092,675,412` 的 `dialogue_posttraining` 状态；第 23、24、25 课实际进入 F 的 tokenizer ID 数分别为 106、95、86，参数 digest 每课均变化，Memory UUID 保持不变、version 为 17，教学 rows 为 25。当前 checkpoint SHA-256 为 `e80b4ecfd61d7a9e8245ed81a9207b6fe9273fdaa11c79ee9a9630efc68fd5bb`；checkpoint、meta、row、snapshot、manifest 的身份已核对一致，pending 和 lease 已清理。其中 `seen_tokens` 是正式训练旧账本与本地教学新增量的历史混合累计值，本地教学自提交 `77b0301` 起另在回执中按 `runtime_advance_tokens` 记录每课实际进入 F 的 token 数，不能反推旧历史已采用同一口径。正式训练仍要求匹配当前源码、配置、数据、AMP、深度与设备的真实硬件回执。回放保留 mmap，计算签名覆盖全部 brain3 Python 模块。当前课程仍为 0 个显式 copy 标签。此前历史视图的 `recent_candidates` 参数绑定问题已经在唯一 `PersistentMemoryStore` 源头修正，当前 BLOCKED 原因只剩 `current_full_history_hardware_probe_pending`。
- **服务器侧待办：** 在一次有界探针中覆盖事件数、真实序列 token、信用跨度 token、监督 token、来源/注解量以及推理 token/anchor 极值，运行真实混合更新、保存及 exact resume。只选 54 事件行不足以覆盖资源极值。回执通过后才可启动统一课程；尚无当前源码的 GPU 回执。
- **同一状态的可中断发声已接入：** `say_next` 每次提交一个 token 或停止本段；`say_turn` 复用它。中间可调用既有观察/思考接口，现场可在 token 边界保存恢复；同一完整读出和记忆来源随状态贯通。没有新增模型参数、调度器或第二份生成实现，合同见唯一设计 §3.0.4。
- **本地人工教学入口已接入，并可执行单次在线更新：** 一次性脚本调用仍统一走 `train_current.ps1 -Action Teach`；常驻对话则保持一个 `OnlineDialogueTrainer`，每条消息调用 `dialogue_turn`。无 `teacher_target` 的消息推进同一个 ThoughtState，不更新参数，也不自动写长期 Memory；同一进程会短暂保留这一轮的连续梯度图。下一条消息带有人类明确给出的 target 时，公开对话入口要求它紧跟同 session 的完整 user→assistant 回合；反馈先作为后继事件进入同一连续时间线并提交当前唯一 v5 PersistentMemoryStore，再由同一个 F 沿 question → attempt → teacher feedback → corrected target 的真实图完成一次 backward/clip/step，回执记录 `connected_live_span`。底层 `learn_response` 的跨 session marker 只用于通用 runtime 事件，不得被教学入口用来绕过“紧跟同 session 纠正”合同。后续提问通过现有 recall_for 和同一 F 读取这段纠正经历，不使用关键词路由，不创建第二模型、第二 Memory 或第二答案路径。每课只打开同一 F 的动态坐标（liquid/homeostasis/recall gate/stop/readout bias），原子替换唯一 `checkpoints/brain3.pt`，并保存连续现场 snapshot；checkpoint、snapshot、manifest 共同绑定 Memory UUID/version。checkpoint 保留课程游标、row order、credit 边界和 RNG；online receipt 单独记录 Adam 边界，下一次入口按参数名恢复同一动态坐标 Adam。快照只保存数值状态，无法恢复 autograd 图；重开进程后若没有新的连续信用图会拒绝直接纠正。v4 记忆库已从原始 v2 Evidence 语料按当前 v5 契约显式重建，608,601 条 train Evidence 仍处于 version 0 / 未观察状态。每课都会重写唯一 checkpoint，属于本地连续学习试验，不是正式统一课程，也不证明能力或 通用智能。更新前写 `.online_pending` 并记录 checkpoint 与 Memory 起点；反馈 Memory 先提交，随后 checkpoint、row、snapshot、manifest 依次收口，最后清除 pending；只差 pending 删除时允许身份核对后的幂等清除，Memory 已推进而后续身份不一致时 trainer poison、pending 保留并要求 canonical reload。
- **语言基础实验合同已写入唯一设计 §12.0：** 下一批教学按连续共同情境、及时轮流、少量词义跨情境重复、模仿/扩展、短组合和间隔迁移组织；文本情境只是共同注意的受控代理。每个事件仍走现有 `observe_event`/`observe_assistant`/`say_next`，每次明确纠正仍只做一次同 F 更新。tiny 合同验证事件顺序、更新回执和重载边界；行为实验使用固定题目、自由回应和预先写定的评分规则。只在原句复读上变好不能算语言形成。
- **本轮主线收口实现已写入唯一源头：** `Brain3BlockLM.cognitive_step` 的 local/recalled bank 统一走分段 masked-softmax；空段或全遮罩段返回有限全零注意力，不放开未来位置，action/argmax/confidence 不读取不可达位置；当只有一段有可达位置时，该段独占注意力质量，即使 recall gate 饱和到端点。`MemoryEvent.valid_at` 已从 JSONL 经过 runtime timeline、PersistentMemory evidence 到恢复现场；本地教学自 `77b0301` 起只按实际进入 `_advance_tokens` 的 tokenizer ID 计数。Teach 使用 canonical `.teach.lock`、checkpoint SHA-256 CAS、原子 pending marker、Memory UUID/version 校验和完整动态 Adam 恢复；损坏 marker、外部 checkpoint 替换、第二写者和路径分叉均 fail-closed。若进程在完整 row/snapshot/manifest 提交后只来不及删除 pending，恢复会逐项核对同一经验、checkpoint、row、snapshot 和 Memory 身份后幂等清除；若保存失败导致内存参数已变，当前 trainer 会 poison，必须从 canonical checkpoint 重载。tiny runtime 允许临时根目录仅用于测试，真实 `train_current.ps1 -Action Teach --update` 只能使用唯一 canonical 路径。
- **语言 probe 历史基线与后续推进：** `brain3/language_probe.py` 的固定 15 题绑定当时 22 条课堂的源事件 tick，延迟回忆、换说法、跨情境组合各 5 题。2026-10-28 的 AMD Radeon RX 6800 XT/DirectML 基线沿同一 F 从 tick `110` 推进到 `140`，timeline token 从 `1931` 到 `2798`；字面命中 `0/15`，三个分组各 `0/5`，15/15 回复触发重复诊断，最后一题 40 个 token 全为 `4330`（`+`），stop 概率约 `1.83e-26–3.22e-26`。该次运行有 lease 和手填 observed_time 的操作 caveat，作为历史诊断保留，不再重复同一题单。随后对同一现场的 8 步续说读出已分解：词表概率约 `8.6e-7`、Memory-copy 概率约 `0.405`、copy gate 约 `0.999`，来源是先前 `print(2 + 3)` 纠正中的 `+`；stop 仍极低。第 23、24、25 课连续教了物体-位置关系和“它”指代，课前尝试依次为 `+`、重复标点、重复标点；更新后做的自由回忆“你刚才把什么放进抽屉了？”仍输出“说的…”循环，但召回证据已指向第 24 课空间关系。当前证据说明经历与记忆链已经推进，语言读出还没有形成可用自由回答。接下来沿同一主体继续有间隔的关系语言经历，再用题面不同的自由回忆和组合问题观察迁移；每一条 probe 也作为真实经历记录，不重复固定 15 题。
- **最新自由回忆读出来源（2026-10-28）：** 从已提交的 `live_runtime.pt` 直接读取 trace，没有重放问题或推进 F。40 个输出 token 全是 id `3318`（“说的”）；copy gate 为 `0.99466–0.99856`，最终选中 token 的混合概率中 `98.68%–99.67%` 来自 copy 项。40 个来源都对应第 25 课教师反馈“‘它’指前面说的书”；虽然同一 recall bank 含有第 24 课“钥匙在抽屉里”，输出仍选了最近的解释短语。词表路径对“说的”也给出 `0.6149–0.6840`，stop 概率为 `7.56e-26–1.43e-25`，所以当前卡点是高 copy gate 与超低 stop 同时存在，且最近反馈提供了高权重的元语言短语。下一步按 CODE_LOGIC_AUDIT 的单一 WIP，用自然短对话和直接正确说法做一次同 F 课堂，再用不同题面和中间经历看关系迁移；记录词表/copy/source/gate/stop，不重放固定 15 题。
- **最终目标仍有本地设计工作：** 同一进程的明确纠正信用已接入，但跨进程信用图恢复、模型自主行动、跨候选主动回忆、生效时间完整透传与真实来源监督、长期资源与跨库恢复边界还未闭合；不能将这些事项写成“只剩租服务器”。保持同一 F，不用固定触发规则冒充主体能力。
- **本次归档收口：** 旧聊天/准入入口与 6 个孤立实验脚本已退役，76 个无现役引用的评估输出、8 个旧交付文件和 2 个旧记录已归档；恢复包保留，原始恢复回执不改写。旧课程进度和设计实验记录移至历史区，当前目录不再保留另一张 Foundation“唯一 WIP”表。位置、原始身份和验证方式见 `docs/history/2026-10-26/cleanup_manifest.json`。

## 当前 WIP 的完成边界

| 范围 | 状态 | 完成依据或剩余要求 |
|---|---|---|
| 已定位的执行断口与可中断发声 | 本轮完成 | 上述源码审查与 109 项目标检查；不外推为全仓库无漏洞 |
| 过时材料与入口整理 | 本轮完成 | 归档清单、当前引用检查、源码文档封印；不重跑模型测试 |
| 同一 F 的最终目标合同 | 尚未闭合 | 同一进程的明确纠正已经沿 question→attempt→feedback→target 直接回传到原问题和第一次回答；跨进程信用图恢复、自主行动、跨候选回忆、有效时间与来源、长期资源和恢复仍未闭合；见 `docs/CODE_LOGIC_AUDIT.md` |
| 本地人工教学收集入口 | 接口完成，活跃行为诊断进行中 | `tools/teach_dialogue.py` 的 canonical Teach 已完成第 23、24、25 条真实更新，运行于 AMD DirectML；global step `2,120,179`，参数 digest 每课均变化，Memory v17、row 25、checkpoint/snapshot/manifest 对齐。三课前的自由尝试从 `+` 变成重复标点；后续自由回忆仍为“说的…”循环。这些工程回执证明学习链运行，不宣称语言能力形成 |
| 语言基础形成实验 | tiny 工程闭环通过；活跃自由发声仍未形成可读回答 | 第 23 课教授“木块在盒子里”，第 24 课换成“钥匙在抽屉里”，第 25 课加入“它”指代。三课都完成参数和 Memory 更新，但自由回忆“你刚才把什么放进抽屉了？”仍输出“说的…”循环；召回证据已指向第 24 课，说明检索到达而语言读出未组织成答案。历史 15 题基线为 `0/15`、三组各 `0/5`、15/15 循环；后续继续做间隔关系语言经历和不同题面的自由回应，不把 teacher-forced loss 或单次更新当成迁移结果。详见 `docs/CODE_LOGIC_AUDIT.md` |
| 共享 F、记忆字段和 Teach 事务收口 | 本轮完成 | 分段 masked-softmax、`valid_at`、真实 F token 账本、单写者/CAS/pending/Memory/Adam 合同均已改源头；定向验证通过；活跃 checkpoint 已沿 canonical Teach 完成一次语言关系课更新 |
| 当前统一课程硬件准入与真实训练 | 等待服务器 | 当前源码的极值探针、真实混合更新、保存与 exact resume；通过后按训练计划执行 |

## 当前 WIP 的逐阶段执行计划（2026-10-27）

本节是本轮执行的具体施工合同，仍属于唯一 WIP。它把“先把语言教会”拆成可以逐项检查的经历、更新、持久化和证据链；它不增加模型、运行时、记忆库或训练入口。每个阶段完成后先把状态写回本表并提交 Git，才进入下一阶段。正式 `Unified` 课程在阶段 F 之前保持阻断。

### 阶段 A：封存当前主线并锁定合同

- **输入：** 当前 `HEAD`、四份未提交权威文档、唯一 `checkpoints/brain3.pt` 的元数据、当前 tokenizer、已完成的收口提交和受影响 tiny 测试。
- **执行入口：** 只读检查 `git diff`、`git status`、`docs/LOCAL_TRAINING_READINESS.json`、`brain3.architecture_guard --check`；由主代理逐行确认源码生产者、消费者、optimizer、row、snapshot、manifest、pending 的身份相同。子代理只提供线索，主代理检查真实 diff 和退出码。
- **事件/状态顺序：** 不向活跃 checkpoint 写任何数据；先确认共享 F、`ThoughtState`、`PersistentMemoryStore`、Teach lease/CAS/pending 和真实 F token 账本只有一条实现。
- **涉及源码/文档：** `brain3/block_lm.py`、`brain3/continuous.py`、`brain3/reasoning_training.py`、`tools/teach_dialogue.py`、`brain3/checkpoint.py`、本表、`BRAIN3_ARCHITECTURE.md`、`CODE_LOGIC_AUDIT.md`、`LOCAL_TRAINING_READINESS.json`。
- **允许修改：** 只补充当前 WIP 的权威说明和本轮定向测试；若发现代码合同冲突，改唯一源定义，不在调用处加旁路。
- **持久化：** 不改活跃 `brain3.pt`；只保留 Git 文档/测试 diff。
- **验证命令：** `git diff --check`、`python -m brain3.architecture_guard --check`、受影响的 tiny 测试；不重跑无关全量。
- **完成标准：** 文档身份、源码身份、checkpoint 身份和 readiness 的硬件阻断一致；没有 `.teach.lock`、`.online_pending` 残留，没有第二实现或版本后缀。
- **失败停机：** 发现 checkpoint 外部变化、Memory UUID/version 不一致、重复实现或无法合并的必要语义，立即停在 fail-closed，保留现场，不猜测合并。
- **禁止：** 不执行正式 Unified，不用旧 readiness 绕过硬件 probe，不把已有 22 条记录或本次 `0/15` 基线写成语言形成；在读出分解完成前不追加活跃权重教学。

### 阶段 B：tiny runtime 连续语言经历实验

- **输入：** `tests/test_runtime_loop.py::make_runtime` 生成的临时小模型、临时 tokenizer、临时 checkpoint 和临时 Memory；不接触约 6.87 GB 活跃权重。
- **执行入口：** 只调用现有 `Brain3Runtime`、`OnlineDialogueTrainer.dialogue_turn`、`PersistentMemoryStore` 和 `runtime.restore`。测试中可以顺序重建 runtime 以模拟 reload，但不保留并行第二主体。
- **每课事件顺序：**
  1. 教师在同一 session 给出短共同情境或问题；`dialogue_turn` 先进入 `observe_event`，再由同一个 F 经过 `say_next` 产生模型尝试。
  2. 保留模型原始尝试；教师立即给相关确认、扩展或纠正，反馈仍作为普通 user event 进入同一 timeline。
  3. Teach 先发布与 checkpoint 起点、Memory UUID/version、路径和更新身份绑定的 pending marker；`teacher_target` 明确授权一次 `learn_response`，同一 F 沿 `question → attempt → feedback → target` 保留信用图。
  4. `observe_event(feedback, remember_fact=True)` 在事件已进入 F 后先提交唯一 Memory version；随后 `learn_response` 和 `update_from_result` 只执行一次 backward、clip、Adam，并用 checkpoint SHA-256 CAS 原子替换 canonical 临时 checkpoint。
  5. checkpoint 成功后按 row → snapshot → manifest 顺序收口，最后才清除 pending；若 Memory 已推进但任一后续步骤失败，保留 pending、废弃当前 trainer 内存状态并要求从 canonical checkpoint 重新加载，不能自动猜测合并。
  6. 变更对象、说法或事件关系，不能连续重复同一句 target；间隔后再提问，记录自由回应但不自动纠正。
  7. 从同一 canonical 临时 checkpoint 和同一 Memory 重载 runtime，恢复 snapshot，验证状态、timeline、Memory identity 和后续 F 输入一致。
  8. 最后使用未见过的对象/关系组合 probe；结果只写实验回执，不由测试改写成“学会语言”。
- **建议课程内容：** 使用 tokenizer 已有的少量词形，例如“小梦/用户/预算/三千/两八/多少/记住了/改成”，先跨两个情境建立词义关系，再测试“预算是多少”“用户记住了”等未见表面组合；不连续灌输名字、数学、代码等孤立问答。
- **涉及源码：** 仅测试调用现有 `brain3/continuous.py`、`tools/teach_dialogue.py`、`brain3/persistent_memory.py`、`brain3/checkpoint.py`；不在测试里复制生成、记忆或优化器实现。
- **持久化：** 实验回执写入 `tmp_path`，只记录已有 row、manifest、snapshot、checkpoint receipt、参数摘要和 probe 结果；回执不进入正式 Memory，不成为第二账本。
- **完成标准：** 同一 `runtime.core` 持续承担所有事件；`ticks_done` 和 timeline 单调增长；每课 `global_step + 1`、动态参数 digest 改变、Memory version 正确推进；reload 后状态和 identity 可验证；延迟与未见组合都有独立记录。
- **失败停机：** 随机 tiny 模型若不能迁移，只标记 `insufficient_evidence` 或 `local_memory_only`；不能通过加关键词路由、答案模板、第二解码器或增大课次伪造成功。
- **禁止：** 不把同轮复述、缓存命中、snapshot 存在、progress delta 或单次 loss 下降称为语言形成。

### 阶段 C：reload、延迟和新组合验收

- **输入：** 阶段 B 的临时 checkpoint、row、snapshot、manifest、Memory 数据库和实验回执。
- **执行入口：** 先做一次基础矩阵串行定向测试，分别检查即时目标、间隔 probe、reload 后 probe、表面改写和未见组合；保持 seed、token 预算、更新次数和 tokenizer 不变。基础矩阵闭合后，沿同一条历史在后续教学节点重复同一组 probe，比较小梦自身前后变化，不复制起点、不建立独立 seed 路线。
- **验收指标：**
  - 参数确实更新：每课 receipt 有 `parameter_digest_before != parameter_digest_after`，且 `global_step` 恰增一。
  - 连续状态确实传递：事件前缀不丢，`ThoughtState` 数值状态和 `_timeline_ids` 经过课间延续，不创建第二 F。
  - 记忆确实持久：Memory UUID 不变，版本与 row/snapshot/manifest 对齐，reload 后能从同一 store 建立同一 view。
  - 语言证据分级：原句/同轮复述只能算局部输出；延迟提取算局部记忆候选；跨情境且未见组合成功，才进入“任务限定语言形成候选”。
  - 结论必须由独立 probe 支撑；没有对照差异时保持 `not_established`。
  - **当前可执行 split 和判定：** tiny 合同固定 2 个连续 lesson、1 次 reload，并调用完整 15 题清单来检查同一 runtime 的顺序执行和回执结构；tiny 历史不包含清单绑定的全部源事件，因此其回执中的延迟度量为 unavailable。唯一活跃历史的基线已经从 event tick `110` 和 Memory v14 运行到 tick `140`，结果为 `0/15` 且 15/15 循环；该经历已收口到唯一 live snapshot，不能再把同一 15 题当作未暴露起点重复。后续纵向节点使用预先匹配但不同表面的题目，沿同一时间线记录；完全相同的旧题不反复作为能力测验。`memory_off`、每事件重置、无关反馈和原句重复只作 tiny runtime 的实现边界检查，不构造第二条主体历史。自由生成、teacher-forced loss、EOS、复读比例、源事件间隔和新组合迁移分别记录。
  - **阶段 C 的单一历史检查：** 沿唯一模型与唯一经历时间线依次推进课程，记录每个节点的配对题型、实际 F token 数、更新次数、Memory UUID/version、reload 数值状态、自由输出、teacher-forced loss、EOS/截断、源事件间隔和未见组合。每次 probe 本身也推进 ThoughtState；若其结果要作为小梦后续经历，就将结束后的唯一 live snapshot 收口，参数和长期 Memory 不因此更新。相邻教学 receipt 的参数摘要起点和终点必须衔接；不衔接就记录断点并停止后续教学。纵向比较解释整段连续经历，并结合事件、反馈和记忆变化分析原因。
  - **判定标签固定：** `ENGINEERING_PASS` 表示事件顺序、每课一次更新、Memory/row/snapshot/manifest/checkpoint 身份、reload 数值状态和 delayed/unseen probe 均有记录；`BEHAVIOR_FAIL` 表示预先固定的 probe 在目标情境下未达到预定目标或只复读训练句；`INCONCLUSIVE` 表示样本不足、结果非有限或行为指标暂时无法区分记忆与迁移。本轮 tiny 结果为 `ENGINEERING_PASS`，尚无 `TASK_LIMITED_LANGUAGE_CANDIDATE` 的证据。局部记忆候选至少需要 3 个不同 lesson 后的 reload delayed probe；任务限定语言候选至少需要同一时间线上的 3 个教学节点、多个共同情境和延迟后的未见组合，并在预先固定的 probe 集上达到至少 80% 的预设目标。多节点记录属于同一主体的连续经历，不按独立 seed 或复制主体解释。阈值先于 probe 固定，之后保持不变。
- **失败停机：** 任何 reload、Memory、receipt、row hash 或 checkpoint CAS 失败都拒绝继续下一阶段；保留临时现场供审查。
- **禁止：** 不以 tiny 结果外推 128k 活跃模型、通用语言、主体性或 通用智能。

阶段 B/C 的状态机是单向的：`question_received → endogenous_attempt → teacher_feedback_received → teacher_target_applied → memory_committed → checkpoint_committed → row_snapshot_manifest_committed → pending_cleared`。缺少前一状态、重复 event id、跨 session 纠正、没有明确 target 的纠正、事件或 Memory 写失败、非有限 loss/梯度、参数 digest 未改变、CAS/Adam/snapshot/manifest 不一致，均停在当前状态并保留证据；只有完整提交且身份核对通过才允许下一课。每个 tiny lesson 默认保持同一 runtime timeline，不能把每个事件 reset 成新的主体；“每事件重置”只作为独立消融条件，不能混入完整链。

阶段 B/C 的失败处理固定如下：

| 失败点 | 立即动作 | 保留/恢复边界 |
|---|---|---|
| UTF-8、tokenizer hash、role/source、event id、session 或预算不合法 | 在进入 F 前拒绝 | 不写 Memory、不写 row、不启动 optimizer |
| 观察事件或 recall 的 F 事务失败 | 回滚本次 ThoughtState/timeline/RNG | 保留原始错误和旧 snapshot；不继续当前 lesson |
| Memory 反馈提交失败 | 停在 `teacher_feedback_received` 前 | 不执行 target 更新；不清除旧 pending |
| loss/梯度非有限、objective 无梯度或 digest 不变 | 拒绝 optimizer step | 保留 row 前的 pending；当前 runtime 不再作为下一课来源 |
| Adam 状态缺项/形状错、checkpoint CAS 或原子替换失败 | trainer 标记 poisoned | 保留 pending 和临时证据；只能从 canonical checkpoint 重载 |
| Memory 已推进但 checkpoint/row/snapshot/manifest 身份不一致 | fail-closed | 不猜测回滚/合并，不继续使用已改变内存模型；人工按现有 recovery 合同处理 |
| row、snapshot、manifest、checkpoint、Memory 全部证明同一经验，只剩 pending 删除失败 | 允许下一入口幂等 settle | 逐项核对路径、hash、row count/last id、Memory UUID/version 后才清除 |
| reload、延迟或未见组合 probe 失败 | 结束当前实验条件 | 结果标为 `not_established`/`local_memory_only`，不调参、不挑 checkpoint、不触碰活跃大权重 |

真实入口的所有写入继续受唯一 canonical 路径、`.teach.lock` 单写者和 checkpoint SHA-256 CAS 约束；tiny 测试可以使用临时 root，但不能把自定义路径能力带入 `train_current.ps1 -Action Teach --update`。

### 阶段 D：决定是否扩展到唯一活跃 checkpoint

- **输入：** 阶段 C 的完整回执和源码 HEAD。
- **执行入口：** 主代理先审查真实 diff、测试退出码和回执字段，再决定是否允许一次新的本地教学；没有阶段 C 的延迟/新组合证据就不触碰活跃权重。
- **允许动作：** 若只证明局部记忆，继续在 tiny 课表研究；若满足预注册的任务限定证据，也只能把下一课安排到唯一 `train_current.ps1 -Action Teach --update`，仍是一课一个 checkpoint 更新。
- **持久化：** 活跃路径只能是 `D:\贝叶斯大脑\checkpoints\brain3.pt`、当前 Memory、当前 rows/snapshot/manifest；不产生 `latest/best/candidate/_old/_new`。
- **完成标准：** 任何活跃教学都能从同一 checkpoint、Adam、RNG、Memory UUID/version、row order 和 receipt 恢复；本地课仍不改写硬件 probe 状态。
- **失败停机：** 资源不足、活跃 checkpoint CAS 变化、Memory 版本错配或 evidence 不足，停止在当前阶段，不用旁路继续。

### 阶段 E：连续语言课程的分阶段教学安排

按“经历先于抽象名称”的顺序逐步增加难度：共同情境代理 → 轮流回应 → 少量词/短语跨情境共现 → 模仿与自然扩展 → 熟悉形式的新组合 → 间隔复现 → 新对象、新说法和新关系 probe。每课只引入少量新形式，保留模型自由尝试，教师反馈紧跟当前反应；明确 target 才更新参数。课程记录每课的输入、尝试、反馈、target、event identity、F token 数、参数摘要、Memory 版本和 reload 结果。遇到错误先分析状态、credit 和记忆链，不添加触发器修正输出。

### 阶段 F：服务器硬件 probe 通过后再接 Unified

- **输入：** 当前源码 HEAD、当前 tokenizer/data、真实设备和完整资源极值探针。
- **执行入口：** 通过 `train_current.ps1` 的正式入口执行一次匹配当前源码、配置、深度、AMP、设备和数据的 probe，覆盖事件数、真实 F token、credit span、监督 token、Memory 来源、推理 token/anchor 极值、保存和 exact resume。
- **完成标准：** 只有真实 hardware receipt 与当前 readiness、checkpoint、源码签名全部一致，才解除 `current_full_history_hardware_probe_pending`；随后才按 `docs/UNIFIED_TRAINING_PLAN.md` 启动正式课程。
- **禁止：** 不用 tiny runtime、旧回执、旧 readiness、本地 Teach 或服务器租不到作为正式训练资格替代。

## 历史记录

历史课程、旧任务表和过去的训练状态已移入 [历史施工记录](history/2026-10-26/PROJECT_ROADMAP_RECORDS.md)。归档只保留溯源价值，不覆盖本页当前 WIP，也不自动恢复过去的课程命令。完整位置导航见 [归档索引](history/README.md)。
