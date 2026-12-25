
## 2026-10-20 对话训练器（train-dialogue，源码实现）

- 新模块 `brain3/dialogue_training.py`，入口 `python -m brain3.pretraining train-dialogue`（在参数解析前分流；仍受 no_other_trainer 约束）。
- 阶段门禁：只接受 `learning_stage == dialogue_posttraining` 的 checkpoint；其它阶段直接拒绝并提示先完成 memory。
- 序列化格式（tokenizer 无角色特殊 token，禁止改词表）：`当前时间=…；用户=…` 头、`[新会话]` 边界、`用户：`/`小梦：`/`系统：`/`工具：` 前缀；assistant 回复后接 `<eos>`(id 4)。
- masked CE：只有 assistant 内容与 `<eos>` 计入 loss；角色前缀、user/system/tool、`train_target=false` 的 assistant 全部 -100。`train_block.dense_lm_streamed_backward/eval_nll` 增加 labels 支持，分母改为被监督 token 数；`labels=None` 时与旧行为逐位一致（Foundation 不受影响）。
- 窗口：4096 token，train 重叠 384（仅作上下文）；用绝对下标保证同一 stream 的监督 token 不重复（构建期断言），dev/conf 不重叠。
- 打包：pack_cap=2，不同 user 才可同窗，按 sha256 确定性排序，填满 4096。
- replay：每 16 个对话步插 1 个四域语料 replay 步（计划 §B.3，n=16）。
- LR 冻结 2.8e-7；保存 checkpoint 时带 `dialogue_training` 元数据。
- 测试 `tests/test_dialogue_training.py` 5 项：mask 规则、窗口不重叠且覆盖完整、打包上限/用户隔离、dry-run 阶段与预算、masked CE 与未 mask 不同且有限。
## 2026-10-20 记忆训练器重写（对齐真实 recall 路径）

第一版记忆训练把 recalled bank 造成"随机证据 + 随机位置"，与待预测 token 无关，实测 6 万步 loss 5.54→5.56（EMA 全平），没有任何学习信号，已停训。

重写后的训练探针与官方评测器完全一致：

- probe 证据 → prompt = 前 32 token，targets = 后 8 token；
- `MemoryView(latest_version=store 最新版, observed_through=该证据的观察序号, partitions=("train",), current_document_id/position = self_recall 不设、cross_document 设当前文档)`；
- `recall()` = `store.candidates()`（倒排 token 索引、有界、因果）+ `contextual_candidate_bank()`（同一个 F 把候选 token 序列编码成 K=key(emb[s])、V=value(emb[s+1]) 的转移对）；
- 挂 recalled bank 后走 `reasoning_logits(include_recalled_memory=True)`，anchors 落在 prompt 末位置，masked CE 只算目标 token；
- 每 200 步在 dev 探针上测 `CE(off) - CE(normal)` 的**记忆增益**，写 `memory_gain` 事件；没有正增益就不允许继续盲目耗算力；
- 训练用 store 由 `PersistentMemoryStore` 新建（train/dev 两套，`stage_observed` 以记录顺序为 observed_at），训练与评测共用同一候选选择逻辑。

注意：`cross_document` 的 store 语义是"排除当前文档的当前观察段"，同一文档已结束的更早片段仍可见（`current_document_position` 的 SQL 语义），文档里不得写成"整篇文档全排除"。
## 2026-10-20 记忆阶段改为"混合训练"（owner 指令）

owner 明确：训练不能拆开练，记忆不能脱离语言/推理单独学（"学开车不能先单独练方向盘"）。记忆训练器因此改为**每 5 个更新一个循环**：

- `memory, language, memory, language, reasoning`（记忆 40%，语言 40%，推理 20%）；
- memory 步：prompt 前 32 token → recall 检索 bank → 预测后 8 token（masked CE）；
- language 步：从干净四域 `train_blocks.npy` 取 4096-token block，稠密 next-token CE，防语言退化并让"找笔记"与读文本同时发生；
- reasoning 步：同一 block 上取 anchor 窗口，`reasoning_logits(ticks=2)` 的 anchor CE（维持推理通路，深度训练仍留给 reasoning 阶段）；
- 记忆增益每 200 更新仍在 dev 探针上测 `CE(off)-CE(normal)` 并写日志；
- 结构仍是一个 F、一个 checkpoint；reasoning 阶段的专属多深度训练不变。

`--mix` 可改循环，`--replay-blocks` 指定四域块文件；缺 replay 时语言/推理槽直接拒绝启动（fail-closed）。
## 2026-10-20 审计修复（P0/P1 第一批）

- **阶段起点自动归档**：新增 `checkpoint.archive_checkpoint()`（幂等 copy），记忆训练器/对话训练器在开始训练前自动把当前权重复制到 `checkpoints/archive/brain3_<stage>_<step>.pt`；`promote-memory` 在晋升前归档 `foundation_final_<step>.pt`。从此阶段边界的权重不会被第一次存盘覆盖。
- **推理维护槽改为 Foundation 同款目标**：混合训练的 reasoning 槽从"单深度 ticks=2 CE"改为 `reasoning_logits(ticks=4, collect_depths=True)` + `multi_depth_reasoning_loss`（多深度、过度思考惩罚、anytime 0.5、stop BCE 0.25），避免共享 F 在无监督下让停止策略漂移。
- **记忆步梯度累积**：每个记忆更新累积 4 条探针（LR 不变），降低 batch=1 的梯度噪声；`--accumulate` 可调。
- **训练库扩大**：默认 `store-limit=100000`（原 20000），缩小训练与评测的候选分布差距。
- 测试：`tests/test_checkpoint_archive.py`（幂等/缺失源）+ 既有 638 项全过。
## 2026-10-20 对话训练器加权采样（T5）

- `merge_dialogue.py` 现在把来源写入每行 `source_batch`（hand-written 批次名、cleaned 的 split 名、pool/distilled_pool/distilled_pool_v2）。
- `dialogue_training.py` 数据集改为按来源分组：handwritten / cleaned / mined / distilled；20 步一个采样周期 = 手写 8、语料 3、挖掘 4、蒸馏 5（40%/15%/20%/25%）；每 4 步有一次从"最长 assistant 151–800 字"的长回答池抽样（长回答约 25%），其余从该来源一般池抽样；同池内顺序确定、可重放。
- dry-run 报告每个来源的窗口数与长回答窗口数；训练日志每步带 `source_group` 与 `long_slot`。
- 测试：采样周期配比、来源分类、按来源分组三项新增；对话训练器测试 8 项全过。
## 2026-10-20 对话深度测量工具（T6）

- 新增 `tools/measure_dialogue_depth.py`（只读）：在同一批 dev 对话窗口、同一组被监督 token 上分别算 **depth-0 masked CE**（`dense_lm_streamed_eval_nll` with labels）与 **tick-1 masked CE**（`reasoning_logits(ticks=1)` 在监督位置取 logits）；输出差值与 `add_tick1_supervision`（差值 >0.05 才建议加 tick-1 监督）。
- 用法：`python -B tools/measure_dialogue_depth.py --checkpoint <ckpt> --data <merged/development.jsonl> --tokenizer tools/tokenizer_128k.json --limit 200`。
- 测试：`tests/test_measure_dialogue_depth.py` 覆盖监督位置提取（跳过 -100、拒绝过短输入）。
## 2026-10-20 对话采样改为"供给约束下的加权"（T5 修订）

真实数据实测（`merged/train.jsonl` 建窗后）：手写 656 窗、cleaned 2,381、mined 5,115、distilled 10,816。若按 40% 手写采样，每个 epoch 会把手写窗口重复约 11 次（过拟合、背答案）。

改为**目标份额 + 供给上限 + 缺口再分配**：

- 每个池每 epoch 最多重复 `REPEAT_CAP_PER_EPOCH=3` 次；蒸馏另有 25% 政策上限；
- 目标份额 40/15/20/25 先取整，超出供给上限的部分按各池可用窗口数比例分给还有余量的池；
- 真实数据结果（每 100 次更新）：**手写 10、cleaned 25、mined 40、蒸馏 25**（手写被供给卡在 10%）；
- 调度用确定性等距交错（`build_source_schedule`），长回答池仍每 4 步一次（151–800 字）。
- 这样"占比"不再是一个拍出来的常数，而是由数据量 + 重复上限共同决定；数据补充后比例会自动上升。
## 2026-10-20 记忆阶段验收器（T4）

- 新增 `tools/accept_memory_stage.py`：对 memory_pretraining checkpoint 在 **development 与 confirmation** 两个留出集上调用官方 `tools/evaluate_memory_pretraining.py`，把结果聚合成通过/不通过：
  - 每个 split 必须 `normal_gain_vs_off_ce > 0`、`normal_gain_vs_shuffled_ce > 0`、`future_leaks == 0`、`probes > 0`；
  - 两 splits 都过才通过；输出 `memory_stage_acceptance.json`，通过 exit 0，不通过 exit 2。
- 语言不退化**不在**本工具内，是独立的 competency/clean-ruler 验收步骤（文档与 T4 判据里写明）。
- 测试：`tests/test_accept_memory_stage.py` 覆盖正例、shuffled 反例、泄漏、无探针。
## 2026-10-20 记忆课程"平台即收课"与收课落盘

- 记忆训练器新增收课判据：`--min-updates`（默认 30,000）、`--plateau-window`（默认 5）、`--plateau-tolerance`（默认 0.001 CE）。每次记忆增益评估后，若已完成 ≥min-updates 且最近 window+1 次评估的增益提升 < tolerance，则写 `early_stop` 事件（reason=`gain_plateau`）并停止。
- 无论按预算跑完还是平台提前停，**结束前都强制保存一次 checkpoint**（此前只在 `save_every` 边界存盘，中途收课会丢最后一段进度）；保存的 `memory_training.stop_reason` 记录 `gain_plateau` 或 `update_budget`。
- 返回摘要包含 `completed`、`stopped_early`、`stop_reason`；测试覆盖平台判据（rising 不触发、flat 触发）。
## 2026-10-20 偏好（DPO）训练器（T8）

- 新模块 `brain3/dialogue_preference.py`，入口 `python -m brain3.pretraining train-preference`（参数解析前分流）。
- 阶段门禁：只接受 `dialogue_posttraining` checkpoint。
- 序列化与 SFT 一致：`用户：{prompt}\n小梦：{reply}<eos>`；**只有回复 token 与结尾 `<eos>` 被计分**（prompt 是上下文，不是监督）。
- 参考策略不复制第二个模型：课程开始时用冻结的初始权重为 800 对预先算好 chosen/rejected 的参考 log-prob 并缓存；训练只更新策略，reference 不会漂移，显存只需一个 1.5B 模型 + 优化器。
- DPO 损失 `-logsigmoid(beta * ((logp_c - logp_r) - (ref_c - ref_r)))`，beta=0.1；LR 冻结 2.8e-7；每 100 步记录最近 100 步偏好率，`--min-updates`（默认 1000）+ 平台（5 窗、0.002）可提前收课；平台/预算结束都强制保存，`preference_training` 元数据含 steps/beta/偏好率/stop_reason；开始前自动归档阶段起点权重。
- 测试：`tests/test_dialogue_preference.py`（序列监督位置、DPO 损失在 parity 时=ln2 与方向性、pair 读取）。
## 2026-10-21 阶段指标对比器（T4 语言不退化）

- 新增 `tools/compare_stage_metrics.py`：输入 `--before`（毕业证据目录：`competency_battery.json` + `clean_ruler_result.json`）、`--after`（记忆课程后同样两份 + `memory_stage_acceptance.json`），输出 `stage_metric_comparison.json`。
- 判据（来自任务书，不新造指标）：能力题库准确率下降 ≤0.02 绝对；干净留出 CE 上升 ≤0.010；记忆验收 `passed=true`；三者全过 exit 0，否则 exit 2。
- 测试：`tests/test_compare_stage_metrics.py` 覆盖通过/超限/验收未过。
## 2026-10-21 五套对话评测执行器（T9）

- 新增 `tools/run_dialogue_eval.py`：加载 `dialogue_posttraining` checkpoint，按 SFT 同款序列化（`用户：…`/`小梦：…`）拼 prompt，深度 0 读出贪心解码（与 SFT 监督的读出对齐），对五套评测逐条自动判分：
  - `expected_facts`/`expected` 必须全部出现（归一化后包含）；
  - `forbidden` 一个都不能出现；
  - `order_check` 必须按记录顺序出现（时间顺序集）；
  - anti_flavor 额外禁模板安慰短语 + 必须真的提问（问号）；
  - 输出每套 `total/passed/pass_rate` JSON 与 `human_review_samples.csv`（默认前 200 条，供人工抽检）。
- `--dry-run` 只拼 prompt 不加载模型，用于数据自检。
- 测试：`tests/test_run_dialogue_eval.py` 覆盖两种行格式、归一化、事实/禁用/顺序、AI 味模板与提问要求。
## 2026-10-21 记忆训练库复用（收课/换课程不重建 10 万库）

- `TrainingStore(..., fresh=False)`：打开已提交的训练库，**不再 ingest / stage / commit**，从 `observed_evidence` 直接重建 `evidence_id → observed_at` 索引；缺行直接报错（fail-closed）。
- 训练器新增 `--reuse-store`：cross_document 课程可直接复用 self_recall 建好的 `train_100k.db`（同一语料切片、同一观察顺序），省去约 12 分钟的重建；未指定时仍要求全新库。
- 测试：同库 fresh 构建→关闭→reuse 后 records/observed_at/probe_records 完全一致；不存在的库 reuse 报 `FileNotFoundError`。
## 2026-10-21 阶段语言指标采集器（T4 的 after 证据）

- 新增 `tools/run_stage_language_metrics.py`：一次跑两个官方评测并把结果写到 compare 工具需要的文件名：
  - `tools/evaluate_chinese_clean.py` → `<out>/clean_ruler_result.json`（顶层 `ce`）；
  - `tools/run_foundation_competency_battery.py` → `<out>/competency_battery.json`（顶层 `overall_accuracy`）；
  - 结束后校验两个顶层指标键存在（缺失 fail-closed），写 `language_metrics_summary.json`。
- `--smoke-limit` 可做小样本自检；`--device cpu|cuda|auto`。
- 测试：`tests/test_run_stage_language_metrics.py` 覆盖命令拼装、双键校验、缺文件报错。
## 2026-10-21 对话 SFT 开课前自检（fail-closed）

- 新增 `tools/dialogue_preflight.py`：开课前一次性检查 SFT 课程依赖，全部通过才 exit 0：
  - checkpoint 阶段必须是 `dialogue_posttraining`（加载并走契约校验）；
  - merged train/development 存在、非空、带 `source_batch`；
  - 五套评测文件存在且每条记录带必需键（anti_flavor 的 prompt_user_turns、跨会话/temporal/correction 的 sessions+question_turn+expected/order、identity 的 events+expected_facts）；
  - 偏好对文件每条带 prompt/chosen/rejected；
  - replay blocks 是二维非空数组。
- 缺文件/缺键直接抛错或 verdict=false（exit 2），不拿半套输入开跑。
- 测试：`tests/test_dialogue_preflight.py` 覆盖缺键、缺字段、最小完整输入通过、缺文件 fail-closed。
## 2026-10-21 记忆→对话阶段晋升（证据绑定）

- `tools/accept_memory_stage.py` 的验收 JSON 现在绑定身份：`checkpoint`、`checkpoint_sha256`（整文件哈希）、`checkpoint_step`、`seen_tokens`、`memory_store_uuid`。
- 新增 `stage_promotion.validate_memory_acceptance_evidence()` 与 `promote_memory_checkpoint_to_dialogue()`：
  - 只接受 `memory_pretraining` checkpoint；
  - 验收 schema 必须是 `brain3-memory-stage-acceptance/v1` 且 `passed=true`，dev+confirmation 两集所有 checks 全 true；
  - `checkpoint_sha256`/`checkpoint_step`/`seen_tokens` 必须与当前 checkpoint 完全一致（防止拿别的权重/别的步数晋升）；
  - 晋升前自动归档 `archive/brain3_memory_final_<step>.pt`；只改 extra 元数据（阶段位/能力位/证据），权重/优化器/RNG/游标不动；写 `.stage-promotion.json` 收据。
- `python -m brain3.pretraining promote-dialogue --memory-acceptance-evidence <json>` 入口（解析前分流，需求同其他 promote：不接受 lr/updates 覆盖）。
- 测试：`tests/test_stage_promotion_dialogue.py`（成功晋升+归档+收据、异权重拒绝、非记忆阶段拒绝）。
## 2026-10-21 SFT dev masked-CE 监控

- `dialogue_training.train_dialogue_loop` 新增 `dev_data_path` 与 `validate_every`（CLI `--dev-data/--validate-every`）：每 N 个更新在 dev 打包窗口（前 64 个）上用 `dense_lm_streamed_eval_nll` 计算 masked CE，写 `dev` 事件（step/dev_ce/windows）；模型切 eval 再切回 train。
- checkpoint 的 `dialogue_training.last_dev_ce` 保存最近一次 dev CE；进度日志可据此判断过拟合（训练 loss 降但 dev CE 回升）。
- 修复返回字段 `windows_per_epoch`：此前误取 dict 长度（恒为 2），改为各来源分组打包窗口总数。
- 测试：dry-run 报告 dev 窗口数与 validate 间隔；对话训练器 10 项测试全过。
## 2026-10-21 时间顺序评测集的真实 schema（开课前发现并修正）

- 用云端真实数据跑 `dialogue_preflight` 时发现：`eval_temporal_order.jsonl` 62 行里只有 29 行有 `order_check`，且它是 **dict**（`{"earlier": "...", "later": "..."}`），不是列表；另外 33 行 `kind=later_value/after_that` 用 expected/forbidden 表达"改成什么/不能答旧值"，本来就不需要 order_check。
- 修正：
  - `dialogue_preflight` 对 temporal_order 只要求 `id/sessions`（不再强制 `order_check`）；
  - `run_dialogue_eval` 判分支持三种形态：dict（earlier 在 later 之前出现）、list（按记录顺序出现）、缺失（不做顺序判定，只判 expected/forbidden）。
- 提前发现的意义：否则开课后第一轮评测会把 33 条 later_value 误判、把 29 条 which_first 的 dict 当列表迭代而永远失败。
- 测试：temporal 三种形态；preflight+eval 共 10 项测试通过。
## 2026-10-21 对话评测解码修正：depth-0 读出（`ticks=0` 不合法）

- 读代码发现 `reasoning_logits` 的 `k <= 0` 会抛 `ticks must be positive`，原评测执行器用 `ticks=0` 会在开课后第一条回复就崩。
- 修正：`run_dialogue_eval.decode_reply` 改为 `reasoning_logits(anchors=[末位], ticks=1, collect_depths=True)`，取 `depth_logits[0]` 解码——这是与 SFT 的 masked CE 相同的 `lm_head(causal encoder state)` depth-0 读出，不是 1 拍后的读出。
- 测试仍覆盖判分与 prompt 构造（解码路径需真实 checkpoint，留到对话阶段运行验证）。
## 2026-10-21 记忆验收阻塞修复：checkpoint tokenizer 身份

- 记忆验收失败原因（真实 bug）：记忆训练器的 `plan` 是 `{}`，保存时 `tokenizer_path=None` → checkpoint 顶层 `tokenizer_hash=None`；官方记忆评测要求 checkpoint 的 tokenizer 身份与语料一致，因此拒绝。
- 修复：
  - 记忆训练器新增 `--tokenizer` 并在保存时写入身份（真实训练缺它会 fail-closed 拒绝启动）；
  - 新增 `checkpoint.restamp_tokenizer_hash(path, tokenizer_path)`：只改 `tokenizer_hash` 字段，经正常原子保存路径重写，并计算重写前后模型张量 SHA-256，若权重有任何变化立即报错；幂等；
  - `python -m brain3.pretraining restamp-tokenizer --checkpoint PATH --tokenizer PATH` 入口。
- 测试：`tests/test_checkpoint_restamp.py` 验证空 hash → 修复为正确 hash、权重逐张量不变、二次调用 unchanged。
## 2026-10-21 记忆训练改为"验收对齐"目标（根因修复）

- 记忆训练步不再用 `reasoning_logits(ticks=2)`，改为与官方评测**同一路径**：`begin_thought(prompt 32 token) → recall → activate_recall → 单次 cognitive_step → lm_head(thought.state)`，对第 33 个 token 算 CE。
- 每个探针同时算 off / normal / shuffled 三个 CE，损失 `CE_normal + 0.5·relu(CE_normal−CE_off+0.01) + 0.5·relu(CE_normal−CE_shuffled+0.01)`：直接优化验收要求的排序（normal 必须优于 off 与 shuffled）。
- 训练内验证改为官方 `evaluate_memory_conditions` + `prepare_ephemeral_eval_store`（完整 development 库，不再是 64 条小库），日志增益与验收口径一致；memory_gain 事件字段不变。
- 测试：`acceptance_aligned_loss` 排序奖惩 + 训练步走评测路径（tiny 模型 2 步）通过。
- 计划：用当前 checkpoint 继续训练 self_recall 15k → cross_document 10k（`--accumulate 2`），再跑官方 02 验收。
## 2026-10-21 验收对齐训练器：验证日志口径修复

- `evaluate_memory_conditions` 返回 `ce`/`normal_gain_vs_off_ce`/`normal_gain_vs_shuffled_ce`，训练器原代码按自定义键 `gain_ce` 读取 → step 1000 首次验证时 `KeyError` 退出。
- 修复：把官方结果映射成训练日志字段（normal_ce/off_ce/shuffled_ce/gain_ce/gain_vs_shuffled_ce/future_leaks），平台判据继续用 gain_ce。
- 测试：tiny 模型 2 步 + `validate_every=1` 走完整官方验证路径，`best_memory_gain` 非空；全量测试通过。
- 运行手册 05 在启动前清理旧 `train_100k_evalfull.db*`（上次崩溃留下的锁）与旧重训日志。
## 2026-10-21 记忆训练加"教师复制"路径（架构已有动作，不加参数）

- 官方 dev 探针 100% 含正确答案转移，但软注意力学不会 → 启用模型自带 `retrieval_action="teacher"`：训练时把检索强制指向"值 token=正确下一词"的转移，前向仍走模型自己的软读头，梯度教 query 对准该证据；评测仍用软检索，不加新参数、不改推理路径。
- 损失：`0.5*(CE_normal + CE_teacher) + 0.5·[relu(CE_normal−CE_off+0.01) + relu(CE_normal−CE_shuffled+0.01)]`；找不到答案转移时退化为 normal+对比项。
- 这是架构预留的监督动作（`cognitive_step(retrieval_action="teacher", teacher_memory_index=...)`），不是补丁；教师索引由候选转移"下一 token==target"精确构造。
- tiny 测试通过；下一轮用该损失继续重训。
## 2026-10-21 记忆门控（owner 已批准）

- owner 批准：可以改模型结构解决记忆用不上的问题，禁止打补丁。
- `Brain3BlockLM` 新增一个根参数 `recall_gate`（初始 -4.0，sigmoid≈0.018，出生即近关闭）：在 `cognitive_step` 里对 recalled K/V 的 attention logits 统一加门偏置；门关闭时 normal≈off（不会更差），梯度仅在记忆真正降低 CE 时把门打开。
- 评测/推理路径不变（仍 soft retrieval，只多了一个已训练参数）；对旧 checkpoint 提供兼容 `load_state_dict`：缺少 `recall_gate` 时按出生值加载，其余键仍严格匹配。
- 测试：出生关闭、旧 checkpoint strict 加载、门控改变 recalled 注意力、normal 读出对门有梯度。
- 用它与既有 teacher 复制路径、对比损失一起重训记忆阶段。
## 2026-10-21 recall 门的独立学习率

- 门的梯度只有 1 个标量，冻结体学习率 2.8e-7 无法在课程内把门从 -4 移到打开；训练器为 `recall_gate` 建独立参数组（`GATE_LR=0.02`），体参数仍冻结 2.8e-7。
- `build_memory_optimizer(model)` 统一构建；加载旧 checkpoint 优化器时只有参数组数一致才恢复（旧 checkpoint 无门组 → 门从出生值重新学），恢复后强制把组 LR 设回 体/门 两档。
- tiny 测试覆盖新优化器路径；记忆测试 10 项通过。
## 2026-10-21 recall 门改为"两分布混合"（更稳的出生行为）

- 门不再对 recalled logits 加偏置（4,000 条 recalled 会让 -4 偏置仍占约 70% 注意力质量），而是把注意力拆成两个归一化分布再混合：
  `attn = (1-g)·softmax(局部 key) ⊕ g·softmax(recalled key)`，`g=sigmoid(recall_gate)`；
- `g→0` 精确等于 memory-off 行为（normal≡off），出生 `recall_gate=-2`（g≈0.12，以局部为主）；
- 门有平滑梯度（`dL/dg = <∂L/∂attn, recalled_attn − local_attn>`），在噪声记忆下会被推向关闭、在 teacher/正常 CE 有收益时被推向打开；评测/推理仍走 soft 检索。
- 测试更新：出生 g<0.2；g=0 与 g=1 输出不同；门有梯度；旧 checkpoint 严格加载。
## 2026-10-21 recall 门可观测化

- 训练日志的每条 `step` 与 `memory_gain` 事件都记录 `recall_gate`（标量）→ 可直接看门朝哪个方向学。
- tiny 训练测试新增断言：2 步之后 `recall_gate` 必须变化（证明门确实被优化器更新、梯度通路有效）。
- 这样后续不再靠推测门是否工作。
## 2026-10-21 记忆检索读取模块获得可学习学习率

- 根因补充：记忆寻址/读取模块（`query`、`context_memory.key/value/output`）在冻结体 LR 2.8e-7 下无法在课程内学会"对准并复制答案"；门因此只学会关闭。
- 训练器优化器改为三组：
  - body：冻结 2.8e-7（绝大多数参数）；
  - retrieval 读取模块：`RETRIEVAL_LR = 5e-5`（约 180×，仅 query/key/value/output 四块）；
  - `recall_gate`：0.02。
- 旧 checkpoint 优化器组数不一致时跳过加载（body 动量重置，接受并监控语言 loss）；门与检索模块从当前值继续。
- 测试：tiny 训练仍通过，门必须发生变化；下一轮看 gate/增益是否开始动。
## 2026-10-21 门同时混合"查询"（修复 normal≠off 的根因）

- 关键发现：`activate_recall` 会把 `thought.query` 换成 `goal_query`，因此即使门=0，normal 的**局部注意力查询**也不同于 off —— 这就是 gate 关到 g=0.04 时 gain 仍 -0.11 的原因。
- 修复：`ThoughtState` 增加 `pre_recall_query`（activate_recall 保存原 query）；`cognitive_step` 用同一个门混合查询：
  `q_eff = normalize((1-g)·q_local_原始 + g·q_goal)`；门=0 时 normal 与 off **严格等价**（新测试 atol 1e-4 验证）。
- 门同时混合 recalled 注意力分布；g→0 与 off 完全一致，g 打开才用记忆。这样"用不上/有害"时门可以真正关闭到中性，不会再有查询替换造成的 0.11 损失。
- 检索读取模块（query/key/value/output）5e-5 组、门 0.02 组保持。

## 2026-10-21 检索读取模块学习率与对比权重上调（训练参数，推理不变）

- 官方 gain 在 4k–6k 步稳定在约 +0.001（4k 的 +0.005 是噪声）：门/teacher 通路工作，但读取模块 5e-5 太慢、对比惩罚 0.5 太弱。
- 改为 retrieval 组 **3e-4**、对比惩罚 **λ=2.0**（内存训练步权重），从最后存档点继续课程；推理/评测路径不变。

## 2026-10-21 soft 注意力的直接监督（shuffled 打平根因）

- 读数：teacher 索引修复后 teacher CE 降到 1.2（复制通路已通），但 normal 与 shuffled CE 差 4e-5 → 软注意力近乎均匀：values 顺序反转后均值不变，normal 永远打不平 shuffled。
- 原因：teacher 硬注意力不需要 query 对准；teacher CE 变小后 query 没有学习压力，软注意力保持均匀。
- 修复（训练目标，推理不变）：`cognitive_step(return_attention=True)` 返回软注意力分布；训练对"正确转移位置"的直接注意力做交叉熵监督（`ATTENTION_WEIGHT=1.0`），并把它与对比损失分开相加，避免污染 normal/off 对比项。
- 这迫使 query 真正对准正确 key，values 关联才能被软路径使用。