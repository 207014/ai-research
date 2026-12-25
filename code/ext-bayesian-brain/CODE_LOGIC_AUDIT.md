# Brain3 主路径源码逻辑审查

日期：2026-10-28。前轮审查基点为 `0eb17bf`；本轮收口从当前唯一主线 `1228e41` 继续，工作树中的源头修正待本次文档同步后形成下一条唯一主线提交，最终身份由 Git 提交记录确定。本文件是审查证据，不建立并列设计；合同以 `BRAIN3_ARCHITECTURE.md` 为准，进度以 `PROJECT_ROADMAP.md` 为准。

本轮按现行 A1–A19 和用户的持续主体目标，检查了生产者、消费者、梯度、提交与恢复路径，修复下列可构造反例。结论限于所列主路径和反例，不是整个仓库所有状态组合的形式化证明，也不覆盖历史 Foundation/结构增长/各沙盒的全部实现。

## 已处理的确定问题

| 项 | 源码反例与影响 | 当前处理 |
|---|---|---|
| 发声首位置停止 | 空 assistant 在训练中首位 stop=1，自由生成却强制先说一个非空 token | 首位置直接遵守同一 stop 头；空 utterance 可保存恢复 |
| stop 目标冲突 | 事件课程用 next-token-is-EOS，reasoning_step 却用 best-depth CE 修改同一头的标签 | 统一课程每个深度使用 EOS 标签；深度效用保留 anytime 目标 |
| 未生效深度参数 | memory_ticks=2 仅存入 runtime 属性，实际每 token 仍一次 F；memory_window 不控制信用图 | 统一课程明确只允许 memory_ticks=1；window 明示旧元数据，真实边界只认 credit_spans，额外思考需真实调用 |
| 初始历史越界 | content 可在 4096 内，而 state/history 上限是 1024；从 norm=2000 开始，首拍后 EMA 仍可能超界 | 连续与 reasoning 初始认知 state/history 均先作绝对半径投影，content 保留 |
| 观察半提交 | 新事件第 2 token 失败，第 1 token 已推进旧 thought，timeline/log 尚未提交 | 候选 ThoughtState 成功后提交；事件级失败恢复 header/session/tokens/log/readout |
| 感官失败残留 | 文本描述已观察、感官 content/KV 已写，随后 F 失败 | 感官候选与整个感官观察事务失败回退 |
| 快照元数据分离 | open event 内容与 latest/log/timeline 可以不同，却用于恢复后的召回 | 先校验最新记录、开放事件、session、token 后缀与内容，再整体提交恢复 |
| 目标返回不一致 | learn_turn.loss 含 0.25×stop，learn_response.loss 仅 CE | learn_turn 复用 learn_response；loss 为 CE，辅助项 sum/count 由唯一训练器加权 |
| 写库分块半可见 | 一次源事件多 chunk，后 chunk 失败前 chunk 已发布 | 所有 chunk 暂存后一次 commit；失败 abort，可见版本不变，未发布的原始证据不当作已观察 |
| 回放主机内存爆涨 | uint32 mmap 被逐行转 int64 并放入列表；20.24 GB 数据变成约 40.48 GB 数组及 123 万对象 | 保留 mmap/原 dtype，仅抽中的 block 转 long tensor |
| exact resume 漏依赖 | encoder/liquid/context_memory 改动不改变训练签名 | 覆盖全部 brain3 Python 源码及训练/验收工具；架构锁同时覆盖 tools |
| 准入报告未接执行 | readiness 写 hardware_pending，但正式 train-reasoning 不消费该门槛 | 正式入口必须有匹配的真实硬件回执；CUDA、源码/配置/数据/深度/AMP/设备不符即拒绝 |
| 探针选择不足 | 最多事件行不等于最多 token/监督量/信用图资源的行 | 按多项真实资源极值取样；用唯一真实训练器、临时权重、固定有界调度、更新/保存/exact resume 产生回执 |
| 公开入口不一致 | 文档规定 train_current.ps1，但 Unified 课程只有旁路命令 | 增加 Unified 调度和完整参数传递；正更新预算必填，直接正式 CLI 也检查源码封印 |
| 旧阶段计划误阻断 | 唯一入口的模型检查把旧 Foundation plan identity 套到已经进入 dialogue_posttraining 的 checkpoint | Foundation plan 仅约束自身阶段；后训练仍由当前 trainer 校验完整数据/Adam/来源合同，未降低 Foundation 门槛 |
| 评估错误通过 | 关系词组反顺序仍共现，集合额外未知项仍可通过 | 字面满足仅 literal_passed；关系/集合/日期时间标记 semantic_review_required，不自动批准语义通过 |

## 2026-10-27 主线收口补充

| 项 | 源码反例与影响 | 当前处理 |
|---|---|---|
| 共享 F 分段检索数学 | local/recalled bank 共用一个全段 softmax；某段全遮罩时对全 `-inf` 求 softmax 会产生 NaN，或用无 mask 的替代路径读到不可达位置；gate 饱和且唯一可读 bank 权重为零时，会把可用证据全部抹掉 | `Brain3BlockLM._masked_softmax` 成为唯一 masked-softmax 出口；两个 bank 各自按真实可达 mask 归一化，空段返回有限全零；仅一段可达时该段获得全部注意力质量；严格因果 mask 同时约束 attention、action logits、argmax 和 confidence。hard/soft/teacher、local-only、recalled-only 和空 bank 共用这一条 F 路径；饱和 gate 与空 local bank 的前向/反向由 `tests/test_cognitive_actions.py` 覆盖 |
| 正式记忆字段链 | JSONL 的有效时间可能在 MemoryEvent 或 assistant 训练目标边界丢失，恢复现场无法证明同一事件身份 | `MemoryEvent.valid_at` 在入口校验后原样传入 `observe_event`、`observe_assistant` 和 `learn_response`，再进入 timeline/Memory evidence/snapshot；非法负数、浮点和布尔值在行边界拒绝 |
| 实际 F token 账本 | 用正文字符长度或包含监督 EOS 的数量更新 `seen_tokens`，会和实际执行的连续 F 量不一致 | `reasoning_training._count_runtime_f_tokens` 包装唯一 `_advance_tokens` 入口；header、session marker、角色前缀、正文和 assistant 前缀按真实 tokenizer ID 计数，未进入 F 的 EOS 不计入；memory、reasoning response、reward 和本地 Teach 调用沿同一出口，online receipt 标明 `token_count_basis=runtime_advance_tokens` |
| Teach 写入身份 | 多个本地写者或外部替换 checkpoint 时，row、snapshot、manifest 和权重可能来自不同更新 | canonical `.teach.lock` 从唯一 checkpoint 读取起覆盖到 row/snapshot/manifest/pending 收口；`save_ckpt` 在 staged payload 完整验证后用 SHA-256 CAS 拒绝外部替换；marker 原子发布并绑定 schema、路径、更新前 hash、Memory UUID/version |
| Teach 恢复边界 | `collect_experience` 可能在打开 PersistentMemory 前先处理带 Memory 身份的 pending，错误拒绝有效恢复，或在缺字段时猜测清除 | canonical `OnlineDialogueTrainer.from_root` 先打开并校验唯一 Memory，再执行 pending settle；collect 的 post-bind 检查保持幂等。marker 缺 schema、路径、完整 hash、UUID/version，或 checkpoint 已变化但无法由同一经验的 manifest、row、snapshot 和 Memory 身份证明完整提交时，均保留 pending 并 fail-closed；完整提交只差最后清理时可幂等清除 |
| 动态 Adam 续接 | 已声明在线学习的 checkpoint 若缺少某个已打开参数的 `step`/`exp_avg`/`exp_avg_sq`，从零动量继续会改变同一 F 的更新历史 | trainer 按已打开动态参数逐项核验状态和形状；缺项直接拒绝。新打开但本课无梯度的坐标在保存前物化零状态，避免下一课静默补动量 |
| 连续语言经历合同 | 把一次纠正误当成语言学习，或在外部加入关键词/模板路由，会切断同一 F 的真实因果经历 | 当前实验只沿 `observe_event → say_next → observe_event(feedback) → learn_response → update_from_result`；tiny-runtime 回执分开记录工程闭环、局部记忆和未见组合迁移，reload/延迟/新组合不通过就停在 `not_established`，不触碰活跃 checkpoint |

上述修改均保持单一 Brain3BlockLM、共享 F、连续 ThoughtState 和同一持久库。未添加答案专家、规则选择正确事实、外部事实裁判或 token 相等生成的伪来源标签。

## A1–A19 逐条覆盖

| 合同 | 实际核对链 | 结论与证据限度 |
|---|---|---|
| A1 | runtime 目标 → stop logits → say_turn；reasoning_step → multi_depth loss | 修复首位置和跨课程标签冲突；不是已学会适时发声的证据 |
| A2 | self_readout → cognitive_step → token_step/显式 readout | 共用同一读出，未引入另一答案网络 |
| A3–A4 | 原事件 → EvidenceRecord → candidate metadata → contextual bank | 来源/顺序/时间进入共享 encoder/bank；未知时间保持未知。有效时间在全部 runtime 入口的完整透传仍欠缺 |
| A5 | attach/clear/carry/refresh/detach/clone/snapshot/restore | 补齐 refresh 的 pre_recall_query；快照校验事件一致性。跨文件崩溃原子性仍不能由内存 rollback 推出 |
| A6 | recall query/K → copy mixture → 显式 copy loss | 共用查询和来源 bank；无按答案 token 相等制造标签 |
| A7 | copy_sources → causal bank position → attention mass/gate → terms | 显式来源才监督，原数据 0 标签。接口正确不等于来源能力已经训练 |
| A8–A9 | memory_event_stream → consume events → observe/response → timeline | 原序逐 token；失败事务修复。每训练行仍是 fresh timeline，不能据此称终身在线学习 |
| A10 | 声明 credit spans → span 内连接 → 边界 detach → row loss | 保守完整历史保留可能依赖；未逐条证明语义必要性，硬件取样也不是全状态资源上界证明 |
| A11 | cue/body → observe_tokens → token_step → commit；EOS stop | 同一 F、EOS 不作观察、截断末 token 已提交；后续本地增量已接通 say_next，见下方补充记录 |
| A12 | 初始 state/history → cognitive_step 投影 → EMA → snapshot radii | 修复初始反例。范数不变量可由投影和凸性推导；不能推出动力学收敛或智能 |
| A13 | runtime terms → merge → backward/clip/Adam | loss 返回统一；正式课程权重/更新归训练器；普通连续对话的 `dialogue_turn` 在显式 teacher target 到达时沿同一时间线保留 question→attempt→feedback→target 的短信用图，再做一次本地更新；`Teach` 仍是一次性脚本入口；两者都不并发、不计入课程更新/硬件准入。snapshot/restart 无法恢复 autograd 图，入口会 fail-closed，不静默改用错误信用跨度 |
| A14 | mmap 抽样 → tensor → autocast → memory+language update | 按需加载，回放和记忆同一次更新；本轮无真实 CUDA 数值/峰值证据 |
| A15 | source/data contract → Adam/RNG/cursors → completed-row save → resume | 完整依赖身份，真实训练器的临时小样例保存恢复通过；活跃权重未更新 |
| A16 | typed grade → per-condition entry → aggregate/report | 不能验证的语义不再伪装为通过；数值结构通过也明示范围 |
| A17 | holdout bytes/manifest/tokenizer/training fingerprints → loader | 题库内容未改，不用于训练/挑 checkpoint；作者为代理，语义独立性未由哈希证明 |
| A18 | lexical/recent candidates → 同一 bank 内 ticks | ACTIVE_RECALL_SUPPORTED=False 仍有效；没有学得的跨候选主动回忆闭环 |
| A19 | local/recalled masks → 分段 softmax → gate 权重 → retrieval policy/action/confidence | 唯一可读段获得完整质量、全遮罩保持零；soft/hard/teacher 饱和 gate 与空 local bank 边界有前向/反向用例。实现合同通过不等于实际检索能力已学会 |

## 对最终目标的判断

当前代码具有持续保留状态并再次执行 F 的基础，训练中有跨事件信用和外部经历记录。以下接口或理论条件尚未完成，不能写成“只剩租服务器”：

1. 从现有状态开始发声、逐 token 让出控制、在输出间接收新事件并继续同一状态：本次后续增量已接通 say_next，say_turn/step_turn 复用同一路径；不等于自主策略已经学会。
2. 主体自己决定何时观察、思考、发声和寻找新证据的可学习合同与因果训练证据；外部定时调用 think_one 本身不证明自主性。
3. `dialogue_turn` 已能把紧跟的明确纠正接入同一 F，并在同一进程沿 question→attempt→feedback→target 的连续图把一次更新直接传回原问题和第一次回答；唯一 checkpoint 边界仍只提交一次更新。跨进程恢复 autograd 图、长期在线恢复、何时固化以及如何防止错误自述变成外部事实仍需独立闭合。
4. 生效时间经完整真实数据路径透传，逐条来源标签与语义依赖监督；不允许用程序猜测标签填补。
5. `_timeline_ids`/局部 K/V 的长期资源增长、语义保持整理、持久库与 live state 跨崩溃的协调。禁止悄悄截断经历冒充无限持续运行。
6. 有界状态、可训练梯度、多种机制组合，并未证明有效泛化、持续学习、顿悟或主观生命。若要从理论推出“必然”，必须给出明确前提及充分性论证；目前没有这样的证明或全球路线排序证据。

这些是按本项目的持续主体目标识别的缺口，不是要求改用常规模型架构。没有用规则调度器替代未完成的模型能力。

## 验证记录

本轮最终验证只针对上述主线收口：共享 F 的空段/全遮罩前向反向有限性与因果可达性、`valid_at` 到 timeline/Memory/snapshot、真实 F token 账本、Teach 第二写者/CAS/pending/路径/Adam 恢复合同，以及受影响 tiny runtime。验证使用临时 checkpoint，不触碰当前约 6.87 GB 活跃权重；正式 Unified 和硬件 probe 均未启动。

- 评估/holdout 作者合同/架构封印范围目标检查：30 passed；未跑污染扫描全数据复查。
- runtime、restore、readiness、新反例与两项 trainer 集成检查：首轮 67 passed / 1 failed。失败测试原先假定未训练模型必然发声，现明确强制负 stop 后只检验 trace/clone 独立性；仅该项重跑通过。
- 新硬件探针编排：在临时小模型上使用真实训练器完成更新、保存和 exact resume；同一检查确认输入 checkpoint 字节未改变。硬件查询/计数是该测试内的替身，未生成项目 GPU PASS 回执。
- 新增初始 reasoning 半径和被篡改开放事件反例，加受影响 restore 检查：20 passed（含已有恢复用例，不累加为不同测试数）。
- PowerShell 语法、Unified 参数路由与 0 budget 拒绝通过，Python 在该路由检查中被替身截获，没有打开活跃权重训练。
- 普通连续对话增量：`tests/test_online_teaching.py` **15 passed**、`tests/test_teach_dialogue.py` **4 passed**；覆盖无 target 的普通回合不更新参数、同一进程保留短信用图、原问题状态在单次更新前收到非零梯度、紧跟纠正沿同一 runtime 做一次更新、行/snapshot/manifest 收口、后续普通回合刷新 live snapshot、快照重开后的直接信用拒绝和既有 Adam/checkpoint 恢复。仍只使用 tiny runtime，未载入 18GB 活跃 checkpoint。
- 连续语言经历合同：当前 `tests/test_language_formation_contract.py` 为 **6 个测试**，只沿一个连续 tiny runtime 和一条时间线检查。它覆盖两课更新、reload、完整 15 题调用、回执和局部工程边界。唯一 probe 定义在 `brain3/language_probe.py`，每题绑定源课堂的 `event_tick`，以事件间隔表示延迟；真实课堂没有墙钟时间，因此不伪造时长。每题记录轨迹序号、实际提问时间、源 tick、实际进入 F 的 token 数、原文、自由回复、recalled evidence 和状态摘要；字面片段匹配标为 `semantic_status=unreviewed`。15 题会依次改变同一个 F，所以不是互相独立的样本。tiny 两课并未复现完整参考历史，延迟字段会标成 unavailable；6 passed 只证明调用和回执合同，不是活跃模型语言行为结果。
- Foundation 计划仅约束本阶段的正反例 2 passed；声明未执行的 memory_ticks=2 拒绝反例 1 passed。实际活跃 checkpoint 的第一次只读模型入口检查暴露旧阶段计划冲突，修复后再检查。
- 最后做源码编译、diff 检查与源码/权威文档封印；不重复已通过用例，不运行全量套件、正式训练或第二次同题 GPU/活跃模型 probe。

## 2026-10-28 当前语言证据与评估入口核对

- 历史基线 `observations/local_teaching/teaching_rows.jsonl` 的前 22 行在线回执从 `global_step` 2,120,155 连续推进到 2,120,176，相邻 `parameter_digest_after` 与下一行 `parameter_digest_before` 全部相同；只有第 22 行保存了实际 F token 数 `96` 和 `runtime_advance_tokens` 口径。因此，这 22 行确认的是逐课更新和持久化连续性，旧 `seen_tokens` 不能用来补出前 21 课的实际语言 token 暴露量，也不能代表泛化行为。
- 当前 `docs/LOCAL_TRAINING_READINESS.json` 的 blocker 是 `current_full_history_hardware_probe_pending`。它约束正式 Unified 课程；本地教学和语言行为评估是另一项工作。此前历史视图 `recent_candidates` 的 SQLite 参数绑定问题已在唯一 `PersistentMemoryStore` 源头增加 `view.latest_version` 参数并由跨版本同 token 用例覆盖；该历史错误不属于当前 readiness blocker。
- 现有评估入口各有边界：`tools/run_stage_language_metrics.py` 汇总 clean CE 与受控 competency accuracy；`tools/run_entity_eval.py` 为 memory-off、wrong-memory、fresh-state 等条件从同一起点建立不同 runtime/store；`tools/run_dialogue_eval.py` 按训练序列化直接调用模型生成。它们都不是沿小梦唯一连续 runtime、记录自由回应并量化延迟/未见组合迁移的完整评估。`tests/test_language_formation_contract.py` 验证 tiny runtime 的经历和保存恢复合同，probe 输出本身不被判成能力通过。
- 在连续主体实验中，probe 也是一次进入 F 的经历。即使不做 optimizer 更新、不写长期 Memory，提问和自由回应仍推进 ThoughtState/timeline；逐字重复会造成真实的先前暴露。真实基线结束后若要让这段经历延续，就保存唯一 live snapshot；后续测量使用匹配但不同的题面，并把题目顺序、源事件间隔和每次暴露写入回执。固定 15 题的 4/5 分项线只适合探索性筛查，不能单独支持语言形成结论；tiny 测试的参考历史不完整，不能计算活跃主体的延迟保持。

### 2026-10-28 活跃主体基线回执

- 基线沿唯一 `Brain3Runtime` 和唯一 `PersistentMemoryStore` 运行，没有参数更新、Memory 写入或第二主体。设备为 AMD Radeon RX 6800 XT，后端为 `torch_directml` 的 `privateuseone:0`；checkpoint 参数量为 `1,547,664,204`，F 宽度为 `4096`。
- 15 题严格按 manifest 顺序推进同一 F。延迟组、换说法组、跨情境组分别为 `0/5`，总字面命中 `0/15`；15/15 回复的重复诊断为 true。最后一题生成 40 个 token，唯一 token id 为 `4330`，解码文本为 `+`，stop 概率落在 `1.825480834058984e-26` 到 `3.215071028259858e-26`。
- 这条现象的因果结论只到“共享发声闭环进入了 `+` 循环吸引态”：`say_next` 读取当前 F 的 `thought_readout`，该读出可能包含词表分布和 recalled-memory copy mixture；回执没有保存两路分数，因此目前不能把责任先归给 memory-copy 或某个递归参数。已做的源头排除是：当前 checkpoint 的 `lm_head.bias` 独立最大值 token 为 `213`，不是 `4330`，所以 bias-only 解释不成立；当前 live snapshot 的 recalled token 列表包含 `4330`，因此 copy 分布仍是需要分解的候选。当前可见的结构事实是本地 Teach 主要打开 liquid/homeostasis/recall/address/stop/self-correction/readout bias，`lm_head.weight` 仍冻结；checkpoint 的 plastic `out` 已有非零范数，但 `takeover_gate` 是非持久 buffer，当前运行时重载后为 `0`，所以这次基线没有测试塑性群体对发声的影响。这个停车语义是现行源码设计，后续要决定它是否符合“同一 F 跨重载保持同一动力学”的主体合同，不能在调用处临时打开 gate。
- 基线从事件 tick `110` 推进到 `140`，timeline token 从 `1931` 增至 `2798`；checkpoint SHA、参数身份、Memory UUID/version 和 row/manifest 身份保持不变。唯一 live snapshot 是这次经历后的现场，不得把它当作未经历 probe 的起点。
- 操作边界保留在回执：推理和第一次 snapshot 写入没有从起点持有 canonical lease，之后才在 lease 下完成 manifest/身份核对；session marker 使用了晚于实际运行时刻的固定 `observed_time`。因此这是一份可追溯的诊断基线，不是墙钟延迟的干净实验。后续不重复同一 15 题，先做同一 F 内的读出分解和源头关系审查。

### 2026-10-28 续说与停止监督追踪

- 从现有 live snapshot 在 DirectML 上只读恢复同一连续现场后，额外调用 8 次 `say_next`，8 次都输出 token `4330`（`+`）；停止概率从 `1.75595e-26` 缓慢升到 `1.81909e-26`，runtime timeline/ticks 从 `2798` 到 `2817`，Memory 仍为 version 14。每一步的词表概率约 `8.6e-7`，Memory-copy 概率约 `0.405`，copy gate 约 `0.999`，最终混合概率约 `0.405`；匹配来源反复指向课堂纠正“可以写 print(2 + 3)”中的 `+`。这次没有 optimizer step，也没有调用 checkpoint、Memory 或 snapshot 保存，因此它是同一初始状态的确定性续说观察，不是独立样本，也不构成一次教学更新。停止概率长期处于 `10^-26` 数量级，而第 22 条课堂仍有 stop 监督且停止项为 `59.7386/9`；这说明目标已经进入训练路径，但自由续说的终止读出尚未被拉回可用范围。该证据把当前循环的直接机制分开为“copy 通道主导 token 选择”和“stop 信号极低”，后续教学应围绕读出与语言关系展开，不能再把旧的 `trace=null` 描述当成当前状态。
- 对唯一 `teaching_rows.jsonl` 的 22 行做结构化汇总后，22 行都含 `stop` 监督项；各行停止损失和为 `52.21–60.25`，计数为 `3–13`，第 22 行为 `59.7386/9`。源码路径确认 `learn_response` 把 `body + EOS` 作为目标，并对 EOS 位置计算停止 BCE；`OnlineDialogueTrainer` 也打开同一 F 中的 `cognitive_stop_head`。所以“没有教结束”或“停止头被冻结”都不是这组证据支持的原因。反而，活跃自由发声的停止概率仍约为 `10^-26`，说明教师强制目标里出现 EOS，与同一 F 自由续说时已经能在正确位置停下，是两种不同的行为结果。
- 本地更新参数为 `2e-6` 学习率、默认 `1.0` 全局梯度裁剪、每条纠正一次 backward/step；停止项在合并目标中的权重为 `0.25`，先按本课目标数平均。以最近一课计，停止项是 `59.74/9`。这些设置说明“监督存在”并不等于“一课更新足以把已饱和的停止读出拉回可用范围”；但现有行回执没有逐位置的更新前后 stop/copy logits，也没有按参数坐标保存梯度，所以仅凭总损失还不能把停滞唯一归因于学习率、裁剪或某一组 F 参数。
- 当前在线开放集合含 `liquid`、homeostasis、recall/address、`cognitive_stop_head`、self-correction 和 `lm_head.bias`，不含 `lm_head.weight`。因此纠正能改变同一个 F 的动力学、门控及全局词表偏置；不能据此说它已经逐步改写了上下文到词语的完整词表映射。反过来，冻结 `lm_head.weight` 也不能单独证明 F 无法形成语言关联，因为状态动力学仍可改变固定读出下的上下文状态。
- **第 25 课后自由回忆的读出归因已完成：** 只读加载 `observations/local_teaching/live_runtime.pt` 中已保存的 tick 154 回应，没有再推进模型。40/40 个 token id 都是 3318，当前 tokenizer 解码为“说的”；词表概率范围为 `0.6149–0.6840`，copy 概率 `0.2603–0.2775`，copy gate `0.99466–0.99856`，最终混合概率 `0.2624–0.2786`，stop 概率 `7.56e-26–1.43e-25`。每个输出 token 的 copy source 都是 evidence `dlg_d640437aec06822eff592f07f4030cf2e8d7a8f4d8efede8b95900418fe48aad`，SQLite 原文为第 25 课反馈“‘它’指前面说的书”；对已选 token 的最终概率作乘积拆分后，copy 项占 `98.68%–99.67%`。同一个 recalled bank 里也有“钥匙在抽屉里”，但发声持续复制了最近反馈里的“说的”。这把失败机制缩到“高 copy gate + 最近元语言反馈成为强 copy source + stop 读出极低”；词表路径本身也给“说的”较高概率，因此不能把问题简化成只调 copy gate。
- **下一项实验：** 继续使用唯一 F 和现有 Teach 事务，做一段自然短对话，教师反馈直接给出正确说法，不加入“某词指前面某物”一类解释句；保存更新前后的词表/copy/gate/stop 读数。经过不同题面和中间经历后，再用换说法询问同一关系，核对输出是否指向新反馈中的正确内容、copy source 是否相关以及 stop 是否恢复。该实验区分“反馈短语被直接复制”与“同一 F 把新关系带到不同表达”，不重复固定 15 题，也不靠再叠孤立事实判断语言形成。

当前唯一活跃 checkpoint 的本地教学收口事实：累计 `global_step=2,120,179`、`seen_tokens=8,092,675,412`，第 23–25 课实际进入 F 的 tokenizer ID 数依次为 106、95、86，Memory UUID 保持 `54fc354d8c6747c99d8cf10e4daac862`、version 为 17，教学 rows 为 25，checkpoint SHA-256 为 `e80b4ecfd61d7a9e8245ed81a9207b6fe9273fdaa11c79ee9a9630efc68fd5bb`。三课每次只更新同一 F 一次，参数 digest 每课均变化；row、snapshot 和 manifest 身份一致，pending 与 lease 已清理。随后的一次无 target 自由回忆只推进 live snapshot，不更新参数或 Memory；输出仍未成为可读回答。上述事实证明本地教学链和持久化继续工作，不构成语言迁移或连续主体能力证据。Teach 的 `attempt_origin` 现在按回答来源固定为 `brain3_generated`、`provided_transcript` 或缺少已保存回答时的 `brain3_regenerated_after_interruption`，恢复次数不再叠加 `_replayed`；历史 22 行保持原样。
- 共享 F 的分段注意力又收紧了一处边界：local/recalled 只有一段存在可达位置时，该段现在获得完整权重，即使 learned recall gate 饱和为 0 或 1；两段都可达时仍按 gate 混合，两段都不可达时保持全零。新增 soft/hard/teacher 三种取证模式、以及 local bank 为空而 recalled bank 可读时的饱和 gate 前向与反向测试，避免唯一可达证据被 gate 数学端点静默抹掉。

### 2026-10-28 第 23 条语言关系课

- 课堂目标是此前未出现的物体-位置关系：`我们一起收拾桌子。我把木块放进盒子里。木块在哪里？`；反馈和目标为 `木块在盒子里。`。该课沿 question → endogenous attempt → teacher feedback → corrected target 的同一 F 事件链进入一次更新，没有新增关键词路径、第二模型或第二 Memory。
- 纠正前的自由尝试仍为连续 `+`，说明新关系已写入学习路径，但当下读出尚未自行组织出目标句。回执的 dialogue loss 为 `86.8648910522461/7`，stop loss 为 `58.53485107421875/7`，总 loss 为 `12.409270286560059`；这组数值是本课监督强度记录，不等同泛化分数。
- 持久化结果为 `global_step 2,120,177`、实际 F token 数 `106`、Memory version `15`、唯一 checkpoint SHA `11bf976e9a7dcb1670b121d9fd7f26cae50988c7cf535b14484a4c8659cb27a8`；row count 从 22 增至 23，row hash、snapshot hash、manifest hash 与 checkpoint/Memory 身份逐项对齐。

### 2026-10-28 第 24、25 条连续关系课与自由回忆

- 第 24 条课堂把同一位置关系换到新对象和新容器：`钥匙在抽屉里。`；第 25 条加入代词回指：`我把书放在桌子上。它在哪里？`，目标为 `书在桌子上。`。两课都沿同一 F 的四事件纠正链各完成一次 backward/Adam/原子 checkpoint 更新，没有增加回答路由。
- 第 24 条课前自由尝试是重复标点 `”，`，第 25 条课前自由尝试仍是重复标点；相较第 23 条的 `+` 循环，输出分布发生了变化，但内容仍未形成可读句子。第 24、25 条的实际 F token 数分别为 `95`、`86`，`global_step` 推进到 `2,120,178`、`2,120,179`，Memory version 推进到 `16`、`17`，每课 parameter digest 均发生变化。
- 在第 25 条课后，用不同题面进行一次不带 target 的自由回忆：`你刚才把什么放进抽屉了？`。回答为“说的…”重复循环，字面上没有返回“钥匙”；但 `recalled` evidence 已包含第 24 条的 `钥匙在抽屉里`，说明回忆证据已经到达同一 F，当前直接断口在语言读出和回答组织，而不是教学经历没有进入 Memory。该回忆推进了同一 live snapshot 的事件 tick `152→154`，没有 optimizer step、参数变化或 Memory version 变化；探针脚本在保存后调用了不存在的 `OnlineDialogueTrainer.close()`，因此进程退出码为 1，保存前的读出和 snapshot 提交均已完成，不重跑该题以免重复暴露。
- 当前持久化收口为 `global_step=2,120,179`、`seen_tokens=8,092,675,412`、Memory UUID `54fc354d8c6747c99d8cf10e4daac862`/version `17`、教学 rows `25`、checkpoint SHA `e80b4ecfd61d7a9e8245ed81a9207b6fe9273fdaa11c79ee9a9630efc68fd5bb`；row hash、snapshot hash、manifest hash 相互一致，`.teach.lock` 与 `.online_pending` 均不存在。

现有资产大文件的 SHA 沿用前轮真实恢复回执，本轮只核对存在/大小并刷新变更源码、文档和小型 manifest 身份；不会把未重复计算的大文件 hash 写成本轮新实测。

冻结题库字节未变。旧 manifest 的 `2026-10-26T15:30:00+08:00` 是手填值，不是实际创建时间测量；本轮于本机实际时间重新签记 unchanged bytes，在 manifest 中保留原声明时间与修正原因。此次修正不构成人类独立审核。

## 后续增量：可中断发声与同一读出

基点 `1617623`，设计合同统一在 §3.0.4。已删除原 `_speak_response` 整段生成实现；`say_turn` 聚合唯一 `say_next`。新增能力不含模型自主策略、在线 optimizer 或规则调度器。唯一认知核心和模型参数结构不变。

- `token_step` 与发声读取同一 `thought_readout`，重新读取当前状态，避免 think/observe/recall 交错后复用旧 logits；非有限读出拒绝提交。
- 一个发声 cursor 指向当前 assistant 日志段，每个已返回 token 都提交到 F/时间线/日志。新观察关闭片段，思考不重放 cue；外部来源与 endogenous 不混写。观察、发声失败恢复同一事务中的 cursor，采样 RNG 随未完成动作回滚。
- 整段接口仍保留其原子返回边界：第二个 token 失败不会让尚未交付的部分回答残留；逐步接口不会撤销此前已经交付的 token。
- `recalled_token_ids` 与同一记忆 bank 保存、恢复和清除；`activate_recall` 同时补传原先遗漏的 copy keys。来源对齐不代替目标 copy 标签。
- schema 4 校验发声 cursor、正文 token、trace、累计 decode 和记忆 bank；半句贪心恢复一致，显式采样 RNG 仍由调用者持有。未实现跨数据库/现场文件崩溃事务或无限资源上界。

一次目标检查：`test_continuous_speech.py`、`test_runtime_loop.py`、`test_runtime_restore_atomic.py`、`test_copy_sources.py`、`test_copy_channel.py`、`test_memory_interface.py`，**109 passed / 13.81 秒**。新增 16 例覆盖交错状态读出、逐步和整段各自失败边界、两种 RNG、半句恢复、元数据篡改拒绝、跨 session、真实来源 bank 与 ByteLevel 多 token 字符解码。3 条已存在的 checkpoint/autocast FutureWarning 不影响检查通过。没有重复已通过检查，没有全量或正式权重/GPU运行。
