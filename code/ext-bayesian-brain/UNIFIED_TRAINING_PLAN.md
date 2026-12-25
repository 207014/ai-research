# Brain3 统一模型训练计划

更新：2026-10-28。本地准备中，**正式训练尚未启动**。准备状态以 `docs/LOCAL_TRAINING_READINESS.json` 为准；文件/契约准备完成不证明硬件可用、学习成功或能力达标。

## 1. 同一模型与权重身份

训练对象仍是同一个 `Brain3BlockLM`、同一个共享 F、同一个连续主体状态。外部持久记忆保存事实与来源；标签监督 F 的读取/复制，不替 F 直接回答。

- 活跃权重唯一入口是 `checkpoints/brain3.pt`。**本文件不内嵌活跃状态的数字快照**——曾内嵌的一份已过期一代并与同仓库记录冲突，退役记录见 [历史材料索引](history/README.md)。当前字节数、global step、seen tokens、Memory version、教学 rows 与 checkpoint SHA256 一律以 `docs/LOCAL_TRAINING_READINESS.json` 的 `checkpoint_metadata` 为准，checkpoint 文件侧的同时点记录见 `checkpoints/brain3.meta.json`。这份状态沿同一 Brain3BlockLM、同一共享 F 和同一 PersistentMemory 历史推进；它证明本地更新与持久化链路，不证明语言能力已经形成。
- 旧交付包中的 18,344,063,827 字节权重、SHA256 `59fdfee0bbb33ecf024c399c4f76cdd5a1794e0cdbd7186e8917af903aad429a` 是**历史恢复基线**，回执见 `docs/ARCHIVE_CHECKPOINT_RECOVERY.json`；它不再是当前活跃 checkpoint 身份。`history/2026-10-26/brain3.pt` 不能混入新起点。
- 第一次继承旧权重必须显式 `--recovery-mode fresh_optimizer`：保留权重和累计训练计数的来源，重建本课程 Adam、课程游标与 RNG。跨计算契约不宣称 exact resume。
- 当前契约一旦保存，checkpoint 写入 `recovery_mode=exact_resume`。后续默认恢复必须匹配 tokenizer、计算源码、数据内容、调度、目标权重、AMP、LR/warmup 和 Adam 身份；不可再次用 fresh_optimizer 清空同一课程的动量。
- 计算身份使用实际源码 SHA256，Git 提交负责版本管理。包内旧源码不能覆盖当前工作树。

## 2. 本地真实资产

只读流扫描外包和嵌套语料包，从指定正规文件成员恢复需要的数据；没有执行旧代码。清单见 `docs/ARCHIVE_ASSET_INVENTORY.json`、`docs/ARCHIVE_CORPUS_INVENTORY.json`，大型资产分别有恢复回执。

| 用途 | 唯一路径 | 身份 |
|---|---|---|
| tokenizer | `tools/tokenizer_128k.json` | 10,180,175 bytes；SHA256 `e2a9ac67158c020a30e07fd889f37255f1238366a7acd88aa4c34cf04aa3da7d` |
| 记忆事件课程 | `data/unified/complete_span_train.jsonl` | 真实归档内容加保守完整历史信用合同；最终 SHA 在 readiness 中 |
| 推理任务 | `data/unified/train_with_cot.jsonl` | 98,837,514 bytes；SHA256 `fc39ff128e9e1ac1229e3c997d511fd695940b915973a91d2fd89ff736d8d155` |
| 语言保护回放 | `corpus_batches/foundation_fourdomain_clean_20261019/train_blocks.npy` | 原成员 replay/train_blocks.npy，20,237,713,536 bytes；SHA 见恢复回执 |
| 冻结行为验收 | `eval/entity_holdout.json` | 24 probes/36 events/6 sessions；SHA256 `ff6867843148c04ce4d5c861ed167fefb3114ff03aeb664114951bef170bf029`；由代理手工撰写，尚无独立人类语义认证 |
| 冻结清单 | `eval/entity_holdout.manifest.json` | 当前 SHA 见 readiness；独立绑定题库、tokenizer、三项训练数据 SHA 与隔离审查，实际记录时间见 frozen_at |

原始归档 memory 数据为 2,828 行、48,327 个监督 assistant 目标、48,325 个信用区间；48,323 个长 2 事件、2 个长 3 事件。原 SHA256 `5ae3a26bd17346336637db30dba2efe47fe5bc2c4fc69b0c0c78733950c8ff35`。每行 credit_span_source=question_to_answer_declared；显式 credit_start、fact_annotations、copy_sources 都为 0。原始字节保留在 `observations/unified_recovered_assets/corpus/data/extra/complete_span_train.jsonl`，供审计重建。

正式准备使用 `conservative_full_history`：没有明确依赖标注时保留整行图，不把最近问题自动当成唯一前因。它保留可能的前因，**不宣称所有事件都已证明必要**。整行长度和 token 数必须重新用于硬件预算；旧“最长 3 events / 13.35 GiB”探针不适用。

准备后仍为 2,828 行/48,327 监督目标，99,283 事件，2,828 个整行信用区间，最长 54 事件；SHA256 `c85a9ce7af6074c96800e6ff2f961765ff7a5ff087e843b65be8326d1556dcaf`。事件正文、顺序与身份未改。

可选 copy_sources 标签格式为 `{target_index,evidence_id,source_position}`：target_index 从回答正文 token 0 开始；source_position 从 evidence token 1 开始；evidence_id 必须对应当前可读 bank 的真实来源。标签经显式标注后才训练 copy/copy_gate；缺标签时合法训练 CE/stop，不用 token 相等推断来源，也不宣称来源监督已闭合。

## 3. 更新与恢复定义

- memory_every=2 时，全局课程位置为偶数的尝试消费 memory 行，奇数消费 reasoning。恢复使用持久化 data_cursor，reward/replay 独立分支关闭。
- 每个 memory 行从空 store 和新 timeline 开始，按真实事件顺序观察；信用区间内图连通，边界 detach。一行各目标按各自 sum/count 归一后合并。
- 每次 memory 参数更新加入语言保护回放，权重 0.2；一次 clip、一次 Adam step。replay_every=0 只关闭额外 replay 分支，不关闭 memory 更新内的回放。
- updates 表示本次要求完成的真实成功 Adam 更新。skip 不计入；默认最多尝试 2×updates 次，可显式 max_attempts。用尽预算时保存已消费游标后报错，不无限循环或伪报完成。
- 前 100 个真实 update 从新 Adam 起点 warmup 至 peak LR；恢复沿 optimizer_start_update 继续，skip 不推进。
- checkpoint 只在完整更新/完整行边界写入。行临时库 UUID/version 仅作已完成行的审计证据，live_state=None；下一行重建空 store/timeline，不恢复已删除临时库。
- 保存完整 Adam、计数、data/memory 游标、RNG、信用边界与签名；诊断不消耗课程 RNG。
- event_id、fact_annotations、copy_sources 贯穿 runtime 入口，选择与梯度仍由同一 F 完成。

## 4. 固定预算与正式准入

| 项 | 值 |
|---|---|
| 真实 update | 4000 |
| memory_every | 2 |
| peak LR | 2e-7 |
| warmup | 新 Adam 起点前 100 个真实 update |
| clip | 全局 norm 1.0 |
| AMP | bf16 |
| 保存 | 每 200 个真实 update，结束/耗尽时保存未保存的完整边界 |
| 深度 | max_ticks=6；memory_ticks=1 固定为每 token 一次 F，不能冒称配置为 2 即执行两拍 |
| 语言保护 | 每个 memory update 1 个 replay block，权重 0.2 |

公开 CLI 默认正式准入；development 只用于明确的工程开发验证，禁止指向唯一活跃 checkpoint。正式 memory 必须有非空回放、有效 tokenizer/checkpoint 身份、有效信用合同、独立冻结 holdout 与清单，以及真实硬件准入回执。原 checkpoint 无当前契约时默认拒绝。

冻结清单 schema 为 brain3-entity-holdout-freeze/1，包含 holdout_sha256、tokenizer_sha256、training_data_sha256（tasks/memory_rows/replay_blocks 三个完整 SHA）、带时区 frozen_at、training_prohibited=true、checkpoint_selection=false。正式入口比较实际输入 SHA，验收 loader 也拒绝题库改动。隔离范围与作者记录在清单；哈希本身不等于语义无污染证明。

## 5. 准备入口与将来启动模板

现在只运行准备盘点，不启动训练：

```powershell
python -B tools/unified_training_readiness.py --output docs/LOCAL_TRAINING_READINESS.json
```

报告只认证所列本地文件和契约。GPU 可用后使用唯一的 `tools/admission_hardware_probe.py`，按真实事件数、序列/监督/信用跨度 token、来源/注解量以及推理 token/anchor 资源极值选取真实样本，在临时权重副本上执行有界真实训练和保存恢复；不写活跃 checkpoint。生成 `docs/UNIFIED_HARDWARE_PROBE.json`，正式训练以 `--hardware-probe-receipt` 提交与当前计算、数据、设备一致的回执。旧三事件探针不能替代，缺少回执会在执行路径实际拒绝。这些探针仅证明被测资源样本，不证明所有未来状态都能装入显存或已经获得能力。

GPU 上准备一次回执的命令（现在不执行，scratch-dir 需容纳完整权重/Adam 保存及临时写入）：

```powershell
python -B -m tools.admission_hardware_probe --checkpoint checkpoints/brain3.pt --tokenizer tools/tokenizer_128k.json --tasks data/unified/train_with_cot.jsonl --memory-rows data/unified/complete_span_train.jsonl --replay-blocks corpus_batches/foundation_fourdomain_clean_20261019/train_blocks.npy --amp bf16 --memory-ticks 1 --max-ticks 6 --output docs/UNIFIED_HARDWARE_PROBE.json
```

之后准备报告可以接受 `--hardware-probe-receipt docs/UNIFIED_HARDWARE_PROBE.json`；训练仍再次核对所有输入，不把静态 JSON 的 ready 字段当作执行授权。云端唯一公开训练入口也需 PowerShell（pwsh）。

所有正式训练都经过唯一公开入口 `train_current.ps1`。`Unified` 动作先执行 architecture check，再调度内部 `train-reasoning`；其 `-Updates` 必须显式为正整数，默认 0 会在模型加载前拒绝。课程参数由 `-TrainingArguments` 原样传递，更新预算只通过 `-Updates` 设置。

以下为准入项齐全后的固定 PowerShell 模板，当前不执行：

```powershell
$courseArguments = @(
  '--checkpoint', 'checkpoints/brain3.pt',
  '--tasks', 'data/unified/train_with_cot.jsonl',
  '--tokenizer', 'tools/tokenizer_128k.json',
  '--memory-rows', 'data/unified/complete_span_train.jsonl',
  '--memory-every', '2', '--memory-ticks', '1', '--memory-window', '3',
  '--replay-blocks', 'corpus_batches/foundation_fourdomain_clean_20261019/train_blocks.npy',
  '--replay-every', '0',
  '--holdout', 'eval/entity_holdout.json',
  '--holdout-manifest', 'eval/entity_holdout.manifest.json',
  '--hardware-probe-receipt', 'docs/UNIFIED_HARDWARE_PROBE.json',
  '--save-every', '200', '--validate-every', '0',
  '--lr', '2e-7', '--warmup-updates', '100', '--amp', 'bf16', '--max-ticks', '6',
  '--recovery-mode', 'fresh_optimizer'
)
./train_current.ps1 -Action Unified -Updates 4000 -TrainingArguments $courseArguments
```

后续续跑保留同一签名内参数，去掉 `--recovery-mode fresh_optimizer`，将 `-Updates` 写成尚余真实更新数。memory_window 当前只作旧接口元数据，不控制截断；实际图边界只由 credit_spans 决定。runtime.ticks 也不能当作每 token 的实际执行拍数，连续额外思考须实际调用 think_one/think。`tools/teach_dialogue.py` 生成的教学行可作为后续 `train-dialogue` 的输入；默认只收集经历，不创建 optimizer、不写参数。显式 `train_current.ps1 -Action Teach ... --update` 会做一次本地在线更新并替换唯一 checkpoint，但它不属于本计划定义的正式统一课程，也不满足硬件准入和冻结验收；录入课堂或一次在线更新都不等于模型已经学会，正式参数更新仍须按当前阶段和对应准入合同进行。

## 6. 验收边界

六题永远是开发诊断，不挑 checkpoint。冻结集按实际覆盖范围报告来源/修订/未知/冲突/实体属性与距离行为，从同一起点派生 normal/memory-off/wrong-memory/fresh 四条件。缺源标签不能把普通语言 loss 宣称为来源复制监督已闭合。

评估输出把 `literal_passed`、结构规则通过、`semantic_review_required` 分开；关系/集合/日期时间字面满足时仍待语义复核。报告 `semantic_verified=false`，数值范围的自动结构通过也不替代整句语义判断。源码审查发现的反例见 `docs/CODE_LOGIC_AUDIT.md`。

同时报告分域语言 CE 与训练前 baseline、真实样本/update、状态/驱动/内容范数、超界次数、保存恢复身份。当前修复后的源码无正式训练结果；本地工程检查不能替代冻结行为证据。
