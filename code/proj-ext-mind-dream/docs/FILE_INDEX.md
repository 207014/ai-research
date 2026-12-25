> **历史档案 · 非现行入口。** 历史文件与证据路径索引。下文的“唯一正式主体”“当前”和执行卡都是当时口径；这些路径只供查档，不用于正式续接。 唯一现行入口：[README.md](../README.md)。

# 文件与证据索引

2026-11-18 现行入口：`scripts/world_live.py`；唯一活体 `work/life/subject.json`。旧 `work/world_v2/subject.json`、`work/c16/` 的学习/冻结端点和 `work/c17/` 的续点已移动至 `work/archive/pre-local-growth-20261118/`，分别为 `subject_130000.json`、`subject_130640.json`、`frozen_130640.json`、`subject_130784.json`。课程材料仍在原位。以下原路径只解释历史来源。

最新默认学习修复：[learning_saturation_20261109.json](../receipts/learning_saturation_20261109.json)记录饱和根因、当前公式、154项相关检查与旧夹具纠正；[actual_update.json](../work/learning_saturation/20261109/actual_update.json)保存第7792题实际情境的单次工程计算，不是新增训练成绩。

整理日期：2026-11-07。项目根目录为 D:/幻梦。本文统一查找入口与保留规则，不复制理论、成绩或另一套教学计划。路径按原位置保留；目录名中的 final、new、legacy 不构成有效性或最新版本证明。

## 1. 按用途查文件

| 用途 | 唯一入口 |
|---|---|
| 项目总览 | [README](../README.md) |
| 目标、红线、指导和实施职责 | [PROJECT_CHARTER](PROJECT_CHARTER.md)、[AGENTS](../AGENTS.md) |
| 原始理论和后续修正出处 | [THEORY](THEORY.md)、[原文](theory/幻.txt)，原文按字节保留 |
| 运行、学习、授权、持久化合同 | [SEED_CORE_SPEC](SEED_CORE_SPEC.md)、[FORGETTING_CONTRACT](FORGETTING_CONTRACT.md) |
| 当前事实、主体进度和证据限制 | [STATUS](STATUS.md) |
| 有限实施事项、理论对齐、未完成的自主组织 | [THEORY_ALIGNMENT_PLAN](THEORY_ALIGNMENT_PLAN.md) |
| 课程理由、具体调用、预算、停课和后续路线 | [LEARNING_CURRICULUM](LEARNING_CURRICULUM.md)，第 9–13 节是执行卡、历史容量现场及独立评估恢复合同 |
| 唯一规范实现及测试 | [mind_seed](../mind_seed)、[scripts](../scripts)、[tests](../tests)；Git main 记录版本 |

## 2. 主体和课程文件

| 位置 | 含义与操作边界 |
|---|---|
| [work/character_subject](../work/character_subject) | 唯一正式主体。快照、journal、artifacts、教师账本整体保留；不能按文件新旧删除依赖或为整理调用恢复/训练 |
| [work/sequence_formal](../work/sequence_formal) | 三批正式序列训练的 before/after、结果和取证记录，属于历史成绩 |
| [presence_curriculum_progress.json](../work/character_subject/presence_curriculum_progress.json) | 当前 schema 2 小头与 artifact 引用；C0-001、C0-002、C1-001 均为 completed。统一通过 `_load_presence_progress(root, run_id)` 读取原逻辑请求、rows 和结果；历史 schema 1 归档原位保留 |
| [presence-c0-001](../work/presence_learning/presence-c0-001/) | 历史首个固定 A 窗口及一次比较；原始失败成绩与源码范围保留 |
| [presence-c0-002](../work/presence_learning/presence-c0-002/) | 全字节正式课程原预测、训练、恢复、逐题分析及终点；measurements/a32 完整，ascending256 是保留的原容量阻塞现场。新评估另存 presence_efficiency，不能覆盖此处失败材料 |
| [presence_efficiency](../work/presence_efficiency/) | 本次教师存储/评估设施的基线、源码绑定检查、旧账本离线往返、资源计算及独立评估记录；不属于新正式训练 |
| [presence-c1-001](../work/presence_learning/presence-c1-001/) | 已完成首个32次正式窗口与独立前后测量，实际行为未达标；保留原训练源码、请求、逐题结果及比较，不改写成新成长实现的成绩 |
| [presence-c1-batch-004](../work/presence_learning/presence-c1-batch-004/) | 根据64题换序结果启动的单窗口乱序C1；同一主体从6512步继续，固定256题，输入/空输入各128次，额度2048、grant=0，原生暂停和恢复 |
| [presence-c1-batch-003](../work/presence_learning/presence-c1-batch-003/) | 修后512次正式C1已于2026-11-08 01:56完成：004/005两窗口至6512步，实际判断452/512正确，后窗口245/256，节点17；request固定原计划，result保存完整完成回执，analysis汇总分段和终点，原launch及失败/恢复attempts保留 |
| [presence-c1-batch-002](../work/presence_learning/presence-c1-batch-002/) | 512次正式C1批次已完成，按002/003两个256次窗口执行至6000步；原request.json固定输入与额度，原progress/failure保留首次运行现场。修复后由resume_training.py读取同一计划，source_transition.json记录修复边界，每次恢复进度和结果分别保存于resume_attempts/<id>/；精确逐题记录以正式主体原生教师账本为准 |
| [presence_source_transitions.json](../work/character_subject/presence_source_transitions.json) | 正式presence课程显式修复来源链；保留原合同及旧段来源，绑定同一run、状态断点、进度、预算和新源码，不能通过重写原摘要掩盖升级 |
| [open_growth/20261107](../work/open_growth/20261107/) | 本轮成长链工程的分阶段验收、正式来源只读记录、完整状态隔离安装、内部计算及短续课；continuation是工程副本，结果不回流正式主体 |

状态页维护当前快照编号和摘要，本文不重复维护。隔离评估输出与正式主体互不包含；评估副本禁止回流或作为替代正式主体。

## 3. 当前使用的证据入口

| 材料 | 作用及有效范围 |
|---|---|
| [64题换序与教学接线回执](../receipts/presence_order_transfer_20261108.json)、[冻结检查结果](../work/presence_learning/presence-c1-batch-003/order-transfer64-20261108/result.json) | 有输入32/32、空输入25/32，正式主体与冻结投影不变；显式乱序C1题表的15项定向检查及新课程来源，原评估和历史训练合同保持原样 |
| [修后512次正式完成结果](../work/presence_learning/presence-c1-batch-003/result.json)、[成绩与终点分析](../work/presence_learning/presence-c1-batch-003/analysis.json) | 两窗口均完成，判断452/512正确、后窗口245/256、节点16→17；终点摘要与持久状态相同，属于课内训练成绩，尚未进行修后独立冻结评估 |
| [训练内存故障诊断与恢复回执](../receipts/presence_memory_resume_20261107.json)、[分配测量](../work/growth_archive_buffer/20261107/allocation.json)、[系统内存记录](../work/growth_archive_buffer/20261107/system_memory.json) | 原145题持久断点、MemoryError、Windows资源不足记录及同归档两种读取的实际峰值；未改源码，沿原课程续接，不将格式上限误认成预分配 |
| [生长任务评分根修回执](../receipts/growth_task_score_20261107.json)、[工程报告](../work/growth_task_score/20261107/report.md) | 离线新旧动作由同一教师评分、任务分优先的试用判据与恢复接线；27项定向检查分阶段结果及最终源码绑定。历史取证与正式主体保护单独记录，本轮未追加正式训练 |
| [512次训练完成结果](../work/presence_learning/presence-c1-batch-002/resume_attempts/3b57c8eedfdf4d388dc086f650fb4587/result.json)、[退化只读取证](../work/growth_task_score/20261107/historical_evidence.json) | 最终6000步、满分349/512、实际器官判断406/512；首个退化试用的原等损失保留记录和按摘要恢复的候选。旧成绩不归到新评分实现 |
| [窗口交接修复回执](../receipts/presence_handoff_20261107.json) | 首个256次窗口的231次正确、末尾146次连续正确及原交接失败；活动生长试用跨窗口续接的根修、4项窄检查和第二窗口恢复记录，原失败保留 |
| [训练断路修复回执](../receipts/growth_resume_20261107.json)、[原失败状态归档读回](../work/presence_learning/presence-c1-batch-002/repair_archive_readback.json) | 无效提案继续已有搜索路径、归档表示额度根修、显式来源续接的定向检查与实际恢复记录；原229条结算仍绑定旧源码，后续真实进度另记 |
| [open_growth/20261107/report.md](../work/open_growth/20261107/report.md)、[成长链收口回执](../receipts/open_growth_20261107.json) | 当前成长链实现的有限证据：分阶段验收、8次隔离真实反馈、训练/最终源码分别绑定及正式来源完整性；保留失败与中断范围，不将分次结果写成一次全量全绿 |
| [presence-c1-001/report.md](../work/presence_learning/presence-c1-001/report.md)、[analysis.json](../work/presence_learning/presence-c1-001/analysis.json) | 历史32次正式C1训练及一次比较；与本轮工程和隔离续课分开 |
| [presence-c0-002/report.md](../work/presence_learning/presence-c0-002/report.md) | 原正式训练、A×32 成绩、首次正序容量阻塞及当时未启动的后续部分；保持历史原文 |
| [presence_efficiency 定向输出](../work/presence_efficiency/20261106T094237345031Z_targeted/stdout.txt)、[退出码](../work/presence_efficiency/20261106T094237345031Z_targeted/exitcode.txt)、[回执](../work/presence_efficiency/20261106T094237345031Z_targeted/receipt.json) | 历史设施更新的93项一次通过，绑定其当时源码；不覆盖本轮成长实现或证明行为达标 |
| [ledger_roundtrip.json](../work/presence_efficiency/ledger_roundtrip.json) | 真实旧 256 行在独立目录迁移、原字节归档、完整逻辑往返及实际文件 I/O 计数；不代表正式账本已迁移或训练速度倍数 |
| [resource_bound.json](../work/presence_efficiency/resource_bound.json) | 正序剩余 195 次及逆序 256 次的限定资源计算；前提与实测容量分开记录，不泛化为任意长训练保证 |
| [正序完整测量](../work/presence_efficiency/ascending256/measurement.json)、[逆序完整测量](../work/presence_efficiency/descending256/measurement.json) | 正序原 61 行续接、逆序独立运行；各 256/256 静默，只覆盖两条明确有限轨迹 |
| [正序执行计量](../work/presence_efficiency/ascending256_execution.json)、[逆序执行计量](../work/presence_efficiency/descending256_execution.json) | 实际新增调用、容量峰值、带计量耗时及自然结束结果；不是训练吞吐比较 |
| [integrity.json](../work/presence_efficiency/integrity.json)、[final_evidence.json](../work/presence_efficiency/final_evidence.json) | 最终基线保护、源码绑定、导入前缀核对及有限结论汇总；工作区既有差异保留、未暂存提交 |
| [measurement_capacity_failure.json](../work/presence_learning/presence-c0-002/measurement_capacity_failure.json) | 正序 61 次真实动作、冻结参数核对、容量因果链；不是 256 次通过回执 |
| [presence_payloads_closure/acceptance.json](../work/presence_payloads_closure/acceptance.json) | 输入表链路一次 66 passed、81 deselected、exit 0，绑定本次训练源码 |
| [presence-c0-001/report.md](../work/presence_learning/presence-c0-001/report.md) | 历史固定 A 窗口的预测改善与行为未翻转；原始数据保留 |
| [presence_closure/review.md](../work/presence_closure/review.md) | 主代理的有限交付审查结论、权限限制和未完成项 |
| [presence_closure/final_evidence.json](../work/presence_closure/final_evidence.json) | 最终课程源码绑定、测试和有限样例；不是正式训练成绩 |
| [presence_closure/report.md](../work/presence_closure/report.md) | 实施报告，需与源码和原始记录一起阅读 |
| [presence_closure/integrity.json](../work/presence_closure/integrity.json) | 该轮正式主体、既有源码和 Git index 保护结果 |
| [targeted_tests_1.stdout.txt](../work/presence_closure/targeted_tests_1.stdout.txt)、[退出码](../work/presence_closure/targeted_tests_1.exitcode.txt) | 首轮 40 passed、81 deselected |
| [receipt_measurement_tests.stdout.txt](../work/presence_closure/receipt_measurement_tests.stdout.txt)、[退出码](../work/presence_closure/receipt_measurement_tests.exitcode.txt) | 最后修改相关 7 passed，与首轮集合重合，不能相加 |
| [learning_mechanism.json](../work/theory_first_closure/learning_mechanism.json) | 正式快照的只读机制计算与参数到动作路径；不是训练结果 |
| [theory_full_review_20261106.md](../work/theory_first_closure/theory_full_review_20261106.md) | 原始理论顺序审查记录 |
| [proof_budget_closure](../work/proof_budget_closure) | 对应证明计算修补与有限实例证据，适用范围由 STATUS 指明 |
| [持久容量回执](../receipts/persistence_capacity_validation_20261106.json) | 容量专项的最终源码绑定与历史失败；不等于全量通过 |

presence_closure/closure_evidence.json、review_manifest.json 和 documentation_update_20261106.json 分别是早期实施及对应文档审查时点的证据，均原样保留，不能冒称这些旧摘要覆盖当前文档。本次设施源码、测试和测量证据统一放在 presence_efficiency；当前事实由 STATUS 维护。

## 4. 历史材料和诊断文件

- [receipts](../receipts) 与 [docs/acceptance](acceptance) 保存原回执。撤回项及原因见 STATUS 第 6 节；撤回结论不等于删除原证据。
- work/continuation_acceptance、acceptance_replica_20261105、sequence_acceptance、sequence_acceptance_fixtures、sequence_acceptance_validation、sequence_formal_wrapper_audit、sequence_formal_wrapper_tests 保留相应续学/序列/包装器材料，不能当作当前 presence 成绩。
- work/teacher_contract_*、core_learning_paths_validation、learning_paths_closure 是既有专项记录、夹具与中间材料。查当前通过结论应从 STATUS 进入对应回执，不按目录名选一个看着最新的结果。
- work/probe_*.py 和 work/_dbg_presence 是既有诊断入口及状态。本次未重新审查其全部副作用和引用，原位保留；不因名字含 probe 就默认可对正式主体执行。
- __pycache__、.pytest_cache 属于可再生成缓存，与源码、主体和证据分开。缓存不作为验收材料，本次没有为整理启动项目导入或测试去刷新它们。

## 5. 整理与新增文件规则

1. 一份规范、一份当前事实、一份教学安排；更新对应原文件，不创建 STATUS_new、课程最终版2 或备份实现。
2. 正式主体和有引用的证据保留原路径，不为目录美观批量移动、重命名或删除。快照中的 artifact 引用与文档链接均是依赖。
3. 新课程记录使用第 2 节约定位置，运行身份、训练账本、端点 artifact 和测量回执相互绑定。不要散落新的根目录 probe 脚本；现有入口能完成的操作直接调用。
4. work/ 整体被 Git 忽略，保存本机状态和证据，不是版本历史。源码、规范和选定回执由 Git 管理；未提交工作不可宣称已由 Git 保存，也不能替其他实施方暂存或提交。
5. 文档整理只做链接、内容、摘要及差异核对，不触发正式训练、重复验收或原始理论重写。删材料前须确认无回执、恢复或运行引用，未确认的保留。
