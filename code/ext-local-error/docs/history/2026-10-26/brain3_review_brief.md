# Brain3 / 小梦：现状、架构与问题清单（给外部评审）

更新时间：2026-10-25 19:00（Asia/Shanghai）
代码仓库：`D:\贝叶斯大脑`
云端训练副本：`/root/autodl-tmp/brain3`
架构图：`brain3-research/architecture/brain3_architecture_current.png`

---

## 0. 一句话现状

单模型、单 checkpoint、逐拍延续的连续思维实体已经闭环跑通：观察 → 检索 → 思考（ticks）→ 说话 → 把这一轮写回状态和外部记忆。
但“20 轮后凭问题从外部记忆里取数并答对”还不稳定：历史上最好一次到 **4/6**，当前保存下来的 checkpoint 是 **2/6**，验收硬门未通过。核心问题不是训练量，而是**训练时优化的计算和评测时要求的计算不是同一个**。

---

## 1. 目标与判定标准

### 1.1 目标

- 一个模型 F、一个 checkpoint、一条连续时间线，不按轮重置；
- 深度 = 内部 tick 数（同一 F 反复展开），不是堆层；
- 事实放外部记忆（SQLite），规则/语言能力在权重里；
- 不按普通 LLM benchmark 评判，按“实体级连续性 + 长程记忆取数”评判。

### 1.2 验收（`tools/run_entity_eval.py`）

预置时间线 20 轮（事实、改口、闲聊混合，跨 3 个会话），之后问 6 个问题、做 3 个改口检查。硬门：

| 门 | 要求 |
|---|---|
| continuous_answers_5_of_6 | 连续模式 6 题至少对 5 题 |
| corrections_new_value_2_of_3 | 3 个改口至少 2 个用新值 |
| continuous_beats_off | 连续模式强于“解绑记忆库、保留同一时间线状态” |
| continuous_at_least_fresh | 连续模式不弱于“同记忆库、状态清零” |
| state_bounded_under_1000 | 状态范数 < 1000 |
| no_consecutive_duplicate_replies | 相邻回复重复率 ≤ 0.2 |

评测只在现场由实体自己写记忆：不预填未来事实。

### 1.3 当前结果

| 指标 | 当前 checkpoint | 历史最好 |
|---|---|---|
| 连续问答 | 2 / 6 | 4 / 6 |
| 改口用新值 | 0 / 3 | 2 / 3 |
| 无记忆对照 | 0 / 6 | 0 / 6 |
| 状态清零对照 | 0–1 / 6 | 0 / 6 |
| 状态范数 | 40–50（有界） | 39.9–50.0 |
| 相邻重复 | 0.15（通过） | 0.79（未通过） |
| 语言 CE | 约 5.8–6.0（基线 6.07） | 同 |

历史 4/6 那次的问题作答：预算“两千八”、字数、设备清单、拍摄时间答对；颜色、负责人答错。
**4/6 的完整 checkpoint 在清理磁盘时被覆盖，当前不可恢复，只保留评测 JSON。**

---

## 2. 模型结构

### 2.1 规模与关键配置

- 参数量约 **1.548B**；`dim=4096`；`vocab=128000`；`ticks=4`（运行时多用 2）；`n_anchors=32`。
- 编码器：6 层 causal Conv1d，dilation `(1,2,4,8,16,32)`；5 层 context residual conv，kernel `(65,128,256,512,1024)`；感受野 4097 token。
- 结构生长参数：`growth_base_dim=1024`、`growth_gate=1.0`、`cognitive_expansion_hidden=16384`、`blocks=2`、`cognitive_growth_gate=1.0`、`plastic_newborn_max=2048`、`lm_head_rank=0`、`address_repair_rows 64–1023`、`adaptive_tau=true`、`sync_feedback=true`。
- 状态尺度不变量（本轮新增）：每个 tick 后把 carry 状态归一到当前 observation content 的 RMS。

### 2.2 参数分布（实测）

| 模块 | 参数量 |
|---|---|
| embedding | 524.3M |
| lm_head | 524.4M |
| encoder conv/proj | 16.3M |
| pre1/pre2（state/content 投影） | 33.6M |
| query（地址投影） | 16.8M |
| context_memory（K/V/output） | 50.3M |
| liquid（4d→d 状态转移） | 67.1M |
| cognitive_expansion | 268.5M |
| plastic | 46.1M |
| self head（4 通道） | 0.3M |
| 合计 | 1.548B |

### 2.3 单拍计算（`Brain3BlockLM.reasoning_logits` → `cognitive_step`）

1. 当前输入 token → embedding → causal encoder → `content`（每 anchor 一个向量）。
2. 初始 `state`：新观察为 content；有 carry 时用上一轮状态。
3. 每拍：
   - 本地 bank 检索：`query = address(当前 token)`；`K/V` 来自 token embedding 的投影；
   - 远端记忆 bank 检索：`recall` 候选经同一 F 因果编码成 K/V，并附带可复制 token id；
   - `sync = state * history_mean`；
   - `Liquid(4d→d)` → `+ mem` → Cognitive Expansion → Plastic（零初始化输出）→ Homeostasis；
   - **状态 RMS 归一**（新增）；
   - 4 通道 self head：0=可停止，1=自查，2=复制门，3=召回门。
4. 读出声：`lm_head(state)`，可选与 copy 分布按 gate 混合。

### 2.4 说话语义

- 生成：从“本轮开始时的 thought”做只读读出，逐 token 在上下文中推进，不改状态；
- 说完：用**实际说出的 token id** 做一次 teacher-forced 回写，状态取最后一个 anchor 的输出；
- 训练和推理共用这套语义（`say_turn` / `learn_turn` / `_turn_forward`）。

---

## 3. 运行时闭环（`brain3/continuous.py` 的 `Brain3Runtime`）

```
observe_message(text)         # 编码当前轮，刷新 content/query
  └─ recall_for(text)         # SQLite 检索候选 + 同一 F 因果编码成 K/V + copy ids
  └─ step_turn(...)           # 训练: learn_turn / 推理: say_turn
       ├─ teacher_forced     # 有监督的一轮：算 CE + stop，adopt 最后 anchor
       └─ say_turn            # 读出 + 生成 + 一次回写
  └─ remember_turn(text)      # 把用户事实写进同一个 SQLite，事件时钟单调
```

关键状态字段（`ThoughtState`）：
`state / content / query / history_mean / keys / values / ticks_done / progress / recalled_* / memory_version`。

记忆：
- `PersistentMemoryStore`（SQLite），写入 `write_dialogue_facts`；
- 检索视图 `dialogue_memory_view`，候选数 3；
- 候选按匹配 token 类型/频率/观察时间排序，没有“显式覆盖关系”（改口靠时间排序）。

训练（`brain3/reasoning_training.py` 的 memory 分支）：
- 每行对话重置 thought、临时 store、绑定记忆；
- `learn_stream(turns, optimizer, window=2)`：窗口内跨轮保留图，窗口边界截断（TBPTT）；
- 与 foundation 语言回放按固定比例交替；
- checkpoint 原子保存（tmp + replace），参数名表存在 checkpoint 根部。

---

## 4. 训练与数据

- 统一数据格式：`sessions / events(user|assistant|tool) / train_target`；
- 课程：记忆类数据 + 语言回放（`train_with_cot.jsonl`、`train_blocks.npy`）；
- 历史 runbook 全部在云端 `/root/autodl-tmp/runbooks/`；
- 代表课程：129（2 万步，失败）、131（长行）、132（探针流）、134（远距/硬行）、136/141/143（23 轮实体形状）、140（54 轮过夜）、142（距离+dropout）、144（重平衡）、146–151（小步修正）。
- 每轮课程后都跑同一套实体验收 + 语言 CE。

---

## 5. 已定位的问题（按根因，不按现象）

### P1. 训练目标 ≠ 评测要求的计算（根因）

训练是 teacher-forced 续写：答案 token 就在同一条序列里，且事实往往还在 carry state 里；模型只需要“接着写”。
评测是 free recall：没有答案 token，必须先从外部记忆检索、再把内容组织成答案。
模型优化的是前者，评测考的是后者，所以数据长度/lr/回复样式怎么调都在两个模式之间摆：要么 4/6（靠状态猜中一部分），要么 0–2/6（状态被破坏）。

**证据**：
- 同一上下文，去掉 carry 时首个 token 是“你”（logit -0.04），带 carry 时变成“。”（logit -0.68）；生成 logits 与 teacher-forced logits 数值一致，排除了解码/实现不一致。
- 召回原文里正确答案都在（6/6 题 `candidate_hit=True`），所以不是“找不到”，是“不会用检索结果回答”。

### P2. 事实被放进 ThoughtState，形成“最近状态捷径”

时间线里的每个事实都会更新 carry state；问题与事实距离近时，从状态里就能拿到值，模型没有动力学“必须查外部记忆”。
当距离变远/状态被清空，最短路断掉，模型退回最高频的续写模式（重复“我我我…”“对上了…”）。

### P3. copy 通道是后加的侧通道，且长期未被训练

copy 门由 self head 第 2 通道 sigmoid 控制，原训练只靠共享 CE 间接学习，门长期≈0.5；复制注意力也只对“答案 token 恰好在证据里”的位置有梯度。
我们显式监督 gate（答案在证据里→1）和 copy attention（对准对应证据位置），能保持 4/6 不崩（148/149 实际是保存失败后评估旧模型，无效；150 真训练后 2/6），但**没有从根上改变“模型在用状态猜”的计算**。

### P4. 训练/推理的状态分布不一致（exposure bias）

训练时 carry state 来自 teacher 回复；推理时来自模型自己说出的、可能更短的回复。
一旦自己第一句说错，后续状态进入训练没见过的分布，越聊越坏（这是 140/142/144 复读崩溃的直接机制之一）。

### P5. 回复分布的单一句式吸引子

所有训练数据里约 **78% 的 assistant 轮是 5 句固定确认**（好/知道了/记下了/嗯/可以）。模型最强习惯是“回一句确认”；不确定时直接退回该习惯，长对话里自我强化成复读。
把确认句换成 20 种后，重复门从 0.79 降到 0.15，但答题能力同时下降——因为底层计算没变，只是把一个吸引子换成了另一个。

### P6. 长程状态漂移（已修）

改前 20 轮后状态范数 888、输出恒为“：”；加入“每拍归一到当前 content 的 RMS”后稳定在 40–50，20 轮 teacher-forced CE 从 12–20 降到可学习范围（但未解决取数）。

### P7. 工程问题

- 磁盘满导致 checkpoint 保存失败，训练进程崩掉后 runbook 仍用旧 checkpoint 跑验收，出现两次“结果一模一样”的假实验（148/149）；已加“检测到 Traceback 就拒绝验收”的守卫。
- 清理磁盘时误删了历史最好的 4/6 完整 checkpoint；当前只剩 2/6。
- 评测的时间线回复是自由生成的短确认，重复门衡量的是确认句重复，不完全等于“答题质量”，可能与“5/6”目标冲突。

### P8. 没有“不知道”校准

人会说“记不清”；模型没有可用的 abstention 训练，永远输出一个看起来像答案的串，这会放大错误值。

---

## 6. 为什么之前的调参都不稳（评审重点）

| 做法 | 结果 | 原因 |
|---|---|---|
| 拉长对话 40–54 轮 | 复读 0.97，崩 | 长行里 78% 仍是确认句，吸引子更强；语言回放被稀释 |
| 随机清空状态（dropout 0.55） | 1/6，复读 0.62 | 仍可从别的轮次抄近路；随机破坏状态只制造噪声 |
| 换多样回复 + 专项数据 | 1/6 或 2/6 | 目标函数没变，模型仍在学“续写”而不是“检索后回答” |
| 小 lr 微调 4/6 | 0–1/6 | 4/6 是状态捷径与语言能力的脆弱平衡，目标不改就会推走 |
| 显式 copy 监督 | 保持 4/6 / 2/6 | 侧通道被训练了，但主计算仍是“从状态猜”，不是“把检索结果放进当前上下文” |

---

## 7. 当前设计判断（请评审重点看这几条）

1. **是否应该把“检索结果直接注入当前观察上下文”（RAG-in-loop），而不是让模型通过 copy 侧通道从记忆 bank 里“抠” token？**
   - 人类流程：线索检索 → 想起内容进入工作记忆 → 说出来；不是“复制开关”。
   - 优点：答案就在当前上下文里，模型用已有的语言能力读取，不需要学新的 copy 机制；“最省力路径”=正确路径。
   - 需要决定：注入格式、训练时是否同样注入、状态里是否还保留事实。

2. **ThoughtState 是否就不该承载事实细节，只承载对话态势/目标？**
   事实全部放外部记忆；状态携带事实会制造 P2 的捷径，也解释长程压缩失败。

3. **如何训练“主动回忆”而不是“看着答案续写”？**
   候选方案：答题轮强制无状态 + 检索结果注入；scheduled sampling（用模型自己说出的历史当状态）；或对检索/复制做对比学习。

4. **无限轮的正确判据是什么？**
   我们目前只能说“每轮成本固定、外部记忆无限、状态有界”；缺少随距离（2/8/20/40/80 轮）的正确率曲线来证明“无限”而不是“20 轮过拟合”。

5. **验收协议是否合理？**
   20 轮时间线里的自由回复重复率是否应作为硬门？是否应改成只考“问题→答案”和“改口→新值”，把对话风格单独评？

---

## 8. 复现入口

- 本地测试：`python -m pytest tests -q`（当前 753 passed / 2 skipped）
- 架构锁：`python -B -m brain3.architecture_guard --seal`
- 实体验收：`python -B tools/run_entity_eval.py --checkpoint ... --tokenizer tools/tokenizer_128k.json --ticks 2 --max-new 40`
- 四套记忆评测：`tools/run_dialogue_memory_eval.py`
- 运行时：`brain3/continuous.py`；模型/单拍：`brain3/block_lm.py`；记忆：`brain3/persistent_memory.py`、`brain3/memory_interface.py`
- 云端：`/root/autodl-tmp/brain3`，checkpoint `/root/autodl-tmp/brain3/checkpoints/brain3.pt`（当前 2/6）
- 结果：`/root/autodl-tmp/experiments/entity_acceptance_*.json`；日志 `/root/autodl-tmp/retrain_logs/`

---

## 9. 术语

- **tick**：同一 F 的一次时间展开，深度来源；
- **ThoughtState**：跨轮携带的思维状态（固定大小）；
- **carry**：上一轮结束时的状态作为下一轮初始状态；
- **recall bank**：外部记忆候选经同一 F 因果编码后的 K/V + 可复制 token id；
- **copy 门**：self head 第 2 通道，控制读出声时词表分布与 copy 分布的混合比例；
- **TBPTT**：按窗口截断的随时间反向传播，窗口内跨轮保留图。

---

## 10. 2026-10-25 外部评审核对与修复记录（新增）

### 10.1 评审指出的问题：已逐条对代码确认

1. **记忆 bank 丢失可区分关系**：`memory_interface.py` 只把候选文本 token 送入 F；`observed_at / evidence_id / valid_at / 更新关系` 未进入 K/V。softmax 注意力对候选顺序置换不变，因此“先说 3000 后改 2800”和“先说 2800 后改 3000”会产生相同读出却要求不同答案。**成立，不能靠增加训练量解决。**
2. **copy 通道没有选择“哪一条事实”**：`block_lm.py` 复制打分用 token embedding V，不用上下文 K；同一 token 在不同事实中分数相同，copy 退化为按出现次数加权的词袋。**成立。**
3. **copy 辅助损失二次 softmax**：`continuous.py` 中 `alpha=softmax(scores)` 后训练又做 `softmax(alpha)`；上限 e/(e+N−1)，梯度约 1/N。**成立，确定性数学错误。**
4. **状态取的是预测 EOS 的位置**，并与停止监督共用；**TBPTT 每 2 轮 detach**，未来损失无法训练早期状态选择；**history_mean 是终身累计均值**（新信息权重随 n 下降）；**更新配比**：记忆样本内部每 2 轮一次 optimizer.step，外层只记一个 step，23 轮约 12:1、54 轮约 27:1，长行结论被混淆；**采样**用外层 index，`memory_every=2` 时只访问约一半数据。**全部成立。**
5. **报告需撤回的两点**：
   - teacher forcing 没有让模型看到正在预测的答案 token；因果掩码与 target 对齐正确，真正的缺口是“教师回复轨迹”与“模型自己回复轨迹”的状态分布差异；
   - 历史 4/6 被高估：`1500 到 18500…` 因包含 `1500` 被判对，评分是子串包含。

### 10.2 已修复（commit `66a87ad`，754 测试通过）

- copy 辅助损失改为在概率层直接最大化“匹配证据位置的注意力概率之和”，并加回归测试；
- copy 打分改用上下文 K（`recalled_keys`），同 token 不同位置可区分；
- 记忆行采样改为独立 cursor，覆盖全部行；
- 训练返回真实 `optimizer_steps` 与 `memory_rows_seen`，用于核对更新配比；
- 状态 RMS 不变量保留（解决 888 漂移）。

### 10.3 尝试的模型级改动与验证结果（重要，失败记录）

在 `5c1ea73` 中实现了两处评审建议：

1. 召回 K 加入**观察时间排名基**（让 F 看见更新顺序）；
2. **停止监督与 carried state 解耦**（stop head 从 detached 状态重算，只训练 head）。

验证（152，从 1/6 状态出发，entity-shape 1800 步恢复）：

- 恢复阶段结果 **0/6**，**状态范数最大 2301**（硬门要求 <1000），输出退化为“？？？”、“1 1 1…”。
- 结论：这两处改动在当前训练配方下破坏了状态稳定性，**不能作为已验证修复**；已整体回滚（commit `c8227b0`），保留 66a87ad 的确定性修复。
- 下一步必须**分开验证**（先只加时间基，再只做停止解耦），并先建立状态稳定性的监控阈值，而不是把两处一起上。

### 10.4 当前状态

- 代码保留确定性修复（66a87ad），模型级改动已回滚；
- 正在用历史有效配方重新恢复一个可用 checkpoint，之后再决定是否单独验证 10.3 的某一项；
- 历史 4/6 checkpoint 已丢失，当前目标先恢复到 4/6 级别，再谈 5/6；
- 服务器 2026-10-26 10:21 到期，最终交付包会在到期前重建。

---

## 11. 2026-10-26 02:10 统一方案执行状态（代码闭合，未训练）

- 已按 `brain3_unified_model_plan.md` 的 A1–A18 完成实现，最新提交 `45c17b2`。
- 全量测试 **818 passed, 2 skipped**；`python tools/admission_check.py` **exit 0**。
- 真实 1.548B 权重探针通过：最长 span=3 的行 1051 tokens，前向+反向 **14.71 s**，峰值 **13.35 GiB**，grad_norm 20.01 finite，state_norm 361.3 < 1024。
- 关键修正：删除按答案清 state、删除伪 copy 监督、stop 全位置正负标签、统一 self-readout、记忆元信息进入同一 K、逐 token 真实状态提交、绝对半径按真实权重标定（1024/32768/4096）、memory update 同一次 backward 内含语言保护、完整 checkpoint/recovery、结构化评分与同起点四条件。
- 明确未完成：正式训练未启动；冻结 holdout 文件不存在（报告 `holdout_missing=true`）；A18 只到“候选内多拍读取”（`ACTIVE_RECALL_SUPPORTED=False`）。
- 服务器 2026-10-26 10:21 到期；实测正式训练需约 9–10 小时，因此必须延期或按“代码+准入+归档 checkpoint”交付。

---

## 12. 2026-10-26 06:25 统一训练最终结果（重要，失败记录）

- 训练完成 **4000 个真实 update**（首段 1800；中途 activation-checkpoint 重算不匹配，最后保存后从 1800 续训 2200；续训使用 fresh_optimizer，权重/计数连续）。
- 起点：2026-10-26 00:17 暂停的 18G checkpoint；数据：`complete_span_train.jsonl`（2828 行、48325 spans、最长 3 events）+ 推理任务 + 语言回放；每 100 update 保存。
- 最终结构化开发诊断（`eval/entity_acceptance_160_final.json`，`holdout_missing=true`）：
  - normal **0/6**，memory_off **0/6**，wrong_memory **0/6**，fresh_state **0/6**；
  - state_norm **354–366**（有界，<1024）；
  - repeat_8gram **0.73–0.96**，回复为循环（“你下了下了…”“说的说的…”）；
  - 没有冻结 holdout，不能作正式能力结论。
- 结论：**训练完整跑完，但当前权重没有恢复答题能力，自由生成退化为循环**。训练 loss 下降不能当作能力；这属于训练后暴露的生成/停止/复制路径问题，不把失败写成成功。
- 交付：`/root/autodl-tmp/brain3_delivery_20261026/final/brain3_final_20261026.tar.gz`（22G），内含最终 checkpoint、语料、三段训练日志、验收 JSON、代码、说明；SHA256 见交付目录。

---

## 13. 2026-10-26 09:10 独立复核修正（取代第 12 节的状态口径）

- 最终净保留 **3966** 次新增 update（不是 4000 连续轨迹）；160/160b 各一次重算失败，共 **两次**。
- 正式 memory 课程 1983 次更新 terms **全部只有 dialogue**；stop 正负监督只存在于未被事件课程调用的 `learn_turn`。因此不能说“停止头已训练好、只差生成校准”。
- 无监督 assistant 事件只 refresh 上下文，不执行 F 状态转移；train_target 同时改变了“是否经历该事件”。
- 训练与生成的记忆提交时点不同：训练先写库再回忆，生成先回忆再写库。
- 恢复：memory 取样从本次 cursor=0 开始，保存记录却累加 base cursor；`fresh_optimizer` 重建 Adam。续训不是连续轨迹。
- 信用区间为最近问题→回答，最长 3 events，不能覆盖早期状态选择。
- 按监督 token 归一：memory CE 约 **14.70 → 6.02**（有拟合进展，但不等于学会答题）；语言加权 loss 1.3 已乘 0.2，原始训练 CE 约 6.1。
- 结论撤回：不是“A1–A18 全部闭合，只剩生成路径”；应先统一真实事件/loss 入口、恢复语义、来源与信用数据，再谈自生成历史训练。
- 四条件 0/6、循环、state_norm 354–366、holdout_missing=true 这些事实不变。
