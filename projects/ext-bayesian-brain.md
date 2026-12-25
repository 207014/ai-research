---
id: proj-ext-bayesian-brain
references:
  - D:/贝叶斯大脑/docs/BRAIN3_ARCHITECTURE.md
  - D:/贝叶斯大脑/docs/PROJECT_ROADMAP.md
  - D:/贝叶斯大脑/docs/UNIFIED_TRAINING_PLAN.md
  - D:/贝叶斯大脑/docs/CODE_LOGIC_AUDIT.md
  - D:/贝叶斯大脑/docs/LOCAL_TRAINING_READINESS.json
  - D:/贝叶斯大脑/checkpoints/brain3.meta.json
  - C:/Users/<user>/.dsh/memory/topics/brain3-binding-accuracy-off-by-one-copy.md:11
  - C:/Users/<user>/.dsh/memory/topics/brain3-depth-prior-negative-result.md:11
  - "外部论文/上游仓库未记录"
title: 贝叶斯大脑（Brain3）——一个模型、一个 checkpoint、一条连续思想时间线
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: "Brain3（小梦）：唯一 Brain3BlockLM、唯一 checkpoints/brain3.pt、一条 ThoughtState 连续时间线；深度=内部 tick，事实在外部记忆，规则在权重。统一课程 BLOCKED（缺真实硬件回执）；6.40 GB checkpoint 是唯一模型本体、不能由卡重建 ⇒ keep。"
tags: [Brain3, 连续思想, 唯一模型, 训练准入, 负结果]
source_paths:
  - D:/贝叶斯大脑
  - D:/贝叶斯大脑/README.md
  - D:/贝叶斯大脑/docs/BRAIN3_ARCHITECTURE.md
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 7
  notes: "2026-12-18 复读：README.md(21 行)、BRAIN3_ARCHITECTURE.md(779 行 / 90,914 B)、PROJECT_ROADMAP.md(175 行 / 32,018 B)、UNIFIED_TRAINING_PLAN.md(114 行 / 12,145 B)、CODE_LOGIC_AUDIT.md(145 行 / 32,329 B) 全文；LOCAL_TRAINING_READINESS.json(43,939 B) 的关键字段全量解析；checkpoints/brain3.meta.json(23 行)。并实测目录体量、核对 code/ 副本。未逐行读 brain3/ 111 个源码文件，故 read_level 仍为 partial；训练与测试未由本卡复跑。"
deletion_readiness: keep
what_would_be_lost: "若现在删掉 D:/贝叶斯大脑（实测 220,720 文件 / 103,493,551,430 B / 96.39 GB），会永久失去：(1) **唯一模型本体 checkpoints/brain3.pt（6,871,600,840 B，6.40 GB）与 brain3.meta.json**——不能由卡或代码重建，删后只剩重建配方不是原模型 ⇒ keep；(2) history/ 220,105 文件 53,199,086,846 B（49.55 GB，旧交付与历史回执）、corpus_batches/ 1 文件 20,237,713,536 B（18.85 GB）、observations/ 26 文件 18,583,911,880 B（17.31 GB）、memory/ 5 文件 4,224,101,316 B 等训练原料/历史；(3) brain3/ 111 源码文件 2,321,564 B、tools/ 84 个 11,301,828 B、tests/ 169 个 2,654,920 B，以及 eval/、experiments/ 等未逐份抢救的部分。7 份关键文档 + binding_holdout.py 已逐字进 code/ext-bayesian-brain/，但模型本体与未抢救源码仍只在原目录。"
salvaged_code:
  - code/ext-bayesian-brain/BRAIN3_ARCHITECTURE.md
  - code/ext-bayesian-brain/PROJECT_ROADMAP.md
  - code/ext-bayesian-brain/binding_holdout.py
  - code/ext-bayesian-brain/UNIFIED_TRAINING_PLAN.md
  - code/ext-bayesian-brain/CODE_LOGIC_AUDIT.md
  - code/ext-bayesian-brain/LOCAL_TRAINING_READINESS.json
  - code/ext-bayesian-brain/README.md
  - code/ext-bayesian-brain/brain3.meta.json
  - code/ext-bayesian-brain/train_current.ps1
relations:
  - type: derived_from
    target: proj-ext-general-intelligence
    evidence: "C:/AI/通用智能/项目现状梳理与通用智能路线_20260907.md:17 —— 该盘点把「生产代码根：老模块 + 7 个 DN 新内核文件」与「旧 Brain3 语言系统」记为同一条 DN-Growth 路线的两段；D:/贝叶斯大脑/README.md:1 自名「Brain3（小梦）」"
  - type: contradicts
    target: exp-ext-brain3-eval-instruments
    evidence: "D:/贝叶斯大脑/README.md:10 —— 「接口与检查通过不等于模型已学会，也不证明最终目标必然实现」；实测反例（binding_accuracy=1.0 实为 anchor off-by-one 复制任务、depth 先验 32.81% vs 多数类 35.16%）见该经验卡"
---

## 是什么

`D:\贝叶斯大脑` 是 **Brain3（小梦）**：设计声明只有一句话（`README.md:3` 原文）：

> **一个模型、一个 checkpoint、一条连续思想时间线；深度=内部 tick，事实在外部记忆，规则在权重。**

**唯一入口体系**（`README.md:5-12`）：设计与约束看 `docs/BRAIN3_ARCHITECTURE.md`（"保持同一个 F、同一条状态时间线，**不用外部条件触发器替代模型能力**"）；任务/完成情况/剩余缺口看 `docs/PROJECT_ROADMAP.md`（唯一进度来源）；统一课程执行参数看 `docs/UNIFIED_TRAINING_PLAN.md`（准入证据 `docs/LOCAL_TRAINING_READINESS.json`，**训练器会再次核对真实硬件回执**）；源码审查证据与适用边界看 `docs/CODE_LOGIC_AUDIT.md`。

**运行纪律**（`README.md:12`）：**只**从 `brain3.load_current()` 加载唯一 `checkpoints/brain3.pt`；**只**从 `train_current.ps1` 调度训练；**源码版本以 Git 为准，不在首页另行维护容易过期的提交号或测试总数**。

**禁止事项**（`README.md:19-21`）：

- **不允许补丁/兼容分支/并行模块；直接改唯一实现。**
- **训练前必须先修完所有已知接口断口，并冻结验收；不用半成品训练。**

**历史材料**（`README.md:14-16`）：旧课程状态、失败记录、过时入口与研究输出统一走 `docs/history/README.md`；原交付包在 `history/2026-10-26/delivery/2026-10-26/`（用于溯源与恢复，**其中源码及操作说明不适用于当前工作树**）；**"历史测试结果、旧 GPU 探针和旧训练状态均不授予当前训练资格"**。

## ★ 完成了什么（状态 + 可复算读数）

- 顶层：`.git`、`baselines/`、`brain3/`、`checkpoints/`、`corpus_batches/`、`data/`、`docs/`、`eval/`、`experiments/`、`history/`、`memory/`、`observations/`、`tests/`、`tools/`、`train_current.ps1`、`ARCHITECTURE_LOCK.json`、`.gitattributes`、`pytest.ini`、`README.md`（1,624 B，mtime **2026-10-26**）。
- 关键文档体量：`docs/BRAIN3_ARCHITECTURE.md` **90,914 B**；`docs/PROJECT_ROADMAP.md` **32,018 B**；`docs/history/` 有归档索引与 2026-10-26 交付包。
- `ARCHITECTURE_LOCK.json` + `.gitattributes` 说明该仓也用**架构锁 + 文档/源码同步**这一套（与 `D:\局部误差` 同名机制）。
- 实测目录体量（2026-12-18，`Get-ChildItem -Recurse -File -Force` 逐目录汇总）：总计 **220,720 文件 / 103,493,551,430 B / 96.39 GB**。其中 `checkpoints/` 2 文件 6,871,601,552 B（`brain3.pt` 6,871,600,840 B + `brain3.meta.json` 712 B）；`history/` 220,105 文件 53,199,086,846 B（49.55 GB）；`corpus_batches/` 1 文件 20,237,713,536 B（18.85 GB）；`observations/` 26 文件 18,583,911,880 B（17.31 GB）；`memory/` 5 文件 4,224,101,316 B；`brain3/` 111 文件 2,321,564 B；`tools/` 84 文件 11,301,828 B；`tests/` 169 文件 2,654,920 B；`docs/` 23 文件 648,031 B。

### 2026-12-18 复核：checkpoint 元数据与文档的时点差

- 实盘 `checkpoints/brain3.pt` = **6,871,600,840 B**（不是 6.87 GB 取整）；`checkpoints/brain3.meta.json`（mtime 2026-10-28 05:18:20）写 `global_step=2120180`、`seen_tokens=8092675491`、`persistent_memory.latest_version=18`、`store_uuid=54fc354d8c6747c99d8cf10e4daac862`、`checkpoint_bytes=6871600840`、`learning_stage=dialogue_posttraining`。
- 但 `docs/PROJECT_ROADMAP.md`（05:13）、`docs/CODE_LOGIC_AUDIT.md`（05:12）、`docs/BRAIN3_ARCHITECTURE.md` 写的是 `global_step=2,120,179`、`seen_tokens=8,092,675,412`、Memory v17、teaching rows=25、checkpoint SHA `e80b4ecfd61d7a9e8245ed81a9207b6fe9273fdaa11c79ee9a9630efc68fd5bb`；`LOCAL_TRAINING_READINESS.json`（05:00）的 `checkpoint_metadata.bytes=6,871,600,904`，与实盘差 64 B。⇒ 文档是较早时点，meta 与实盘大小一致且更晚；**两者并列保留，不替项目裁定哪一张是最终权威**，引用前以实际文件/训练器再核。
- **本卡实测完整 SHA-256**：`Get-FileHash D:\贝叶斯大脑\checkpoints\brain3.pt -Algorithm SHA256` → `0130CE82D8CA68A2BB49CF3E2D185F9084C3570A27F9AE9C4004B5131C75E4A1`（6,871,600,840 B），与文档所述 `e80b4ecf…` **不同**。结合 meta 更晚的 step 2,120,180 / Memory v18，说明 checkpoint 在路线图/审计文档写成后被再次更新（多完成一次本地教学更新）；`LOCAL_TRAINING_READINESS.json` 的 sha/bytes 也是旧时点回执。删前必须让训练器重新核验，不能把旧 SHA 当当前身份。
- `git status --short` 实测有大量未提交修改（`brain3/*`、`docs/*`、`tests/*`、`tools/*` 等），最新提交 `a54f1a6 docs: record Brain3 readout attribution`。⇒ 项目仍在活跃改写；模型 checkpoint 身份与源码文档处于演进中，**不可删除**。

## ★ 怎么实现（方法、命令、参数、阈值）

**唯一模型 F（`Brain3BlockLM`）**（`BRAIN3_ARCHITECTURE.md §3`）：七段串成——`DilatedTextEncoder`（严格因果、仅左填充卷积；512 channels；causal dilations 1/2/4/8/16/32，residual dilations 65/128/256/512/1024，感受野 4097）→ `pre1`/`pre2` → contextual addressing（`query` + `DynamicContextMemory` 的 key/value/output）→ `FastLiquidReasoningCell` → 两块共享的 `4096→16384→4096` internal residual nonlinear block → 持久 `ThoughtState` → 唯一共享 `lm_head`（4096→128,000）。语言与推理不是两个模型，是**同一个 F 的两种计算视图**；1/2/4/8/16 拍是**同一个 F 在时间轴上反复调用**，不是多套网络（当前配置默认 ticks=4；实测多拍 PPL 非单调）。当前 checkpoint 的规格（readiness `checkpoint_metadata.config`）：`model_parameters=1,547,664,204`（`model_tensor_count=64`）、vocab 128,000 BPE、dim 4096、conv 512、ticks 4、reasoning anchors 32、cognitive_expansion_hidden 16384、cognitive_expansion_blocks 2、`context_identity_bypass=true`、`growth_gate=1.0`、`mismatch_full_weight=1.0`、`address_repair_gate=1.0`、`cognitive_growth_gate=1.0`。

**状态与上下文记忆**（§4–§5）：唯一运行时 `brain3.continuous.Brain3Runtime` 持有一个 `ThoughtState`：`state`（当前认知状态）、`content`、`query`、`history_mean`、`keys/values`（当前观察的 causal working-memory bank）、`ticks_done`、`last_progress`（后续阶段才附加 bounded recalled memory）。文字/RGB/PCM 观察都注入这同一个 ThoughtState，没有第二聊天模型、视觉专家或音频专家。`DynamicContextMemory` 是**当前上下文**的瞬时因果 K/V（只允许 s<t），不是长期记忆；Foundation 的 key 是 `K_s=key(token_embedding[s])`，相同 token 异语境会 exact collision。两条被实测否决的改法：Q(state+content) 让 8 拍检索 argmax 变化率 26.4%→22.1% 但 8 拍 PPL 50.28→52.03；5% 未适配 contextual key 影子混合也降 held-out。

**长期记忆（§10）**：唯一 F 外部的因果 Evidence/Knowledge 状态，不是第二个神经网络。7 条纪律：durable truth 存 source text/tokens/provenance/time/revision；latent 只是当前 F 的可重建 cache、不是永久真相；`ingest ≠ observed ≠ readable`；预测只能读因果边界前已 observed/committed 的 Evidence；store 只有一个单调 latest；最多一个不可被正式 runtime 读的 staging transaction；禁止 memory branch/alternate future。`observed_through` 因果边界由调用方（训练进程）自称，store 不做交叉校验——这是**刻意的信任边界**，不要当 bug 修。Memory Pretraining 才训练 contextual recalled K/bounded recall，并要求 normal > memory-off / shuffled-memory、future_leaks=0；Foundation 阶段不开放。

**结构增长（§9）**：`brain3.structural_growth` 只读唯一 `brain3.pt` → 内存里构造 widened F → 旧坐标精确复制、新坐标由 output/growth gate 保证出生函数保持 → 继承 Adam moments、新坐标 optimizer moment/年龄从 0 → language/reasoning/final 确定性 preservation check + 新坐标真实得到梯度 → 原子替换同一 checkpoint（不产生 parent/child 并列模型、不重复扩容）。当前已从 1024D 函数保持 widen 到 4096D，并含两块共享 4096→16384→4096 internal-F block。明确禁止：MoE/多专家、独立 answer network、working/latest/best/candidate 多模型、外部条件触发器/KV 塞答案。

**统一训练契约（`UNIFIED_TRAINING_PLAN.md`，2026-10-28）**：唯一公开入口 `train_current.ps1 -Action Unified -Updates <N>` → 内部 `train-reasoning`；`-Updates` 必须显式正整数（默认 0 在加载模型前拒绝）。固定预算：**4000 真实 Adam update**；`memory_every=2`（全局课程偶数次消费 memory 行、奇数次 reasoning）；peak LR **2e-7**；新 Adam 起点前 **100** 个真实 update 线性 warmup；global norm clip **1.0**；**bf16** AMP；每 **200** 个真实 update 保存；`max_ticks=6`、`memory_ticks=1`（每 token 只一次 F；不能把 dummy 配置说成两拍）；每个 memory update 1 个 replay block、权重 **0.2**。`memory_window` 只是旧接口元数据，真实图边界只认 `credit_spans`；memory 行从空 store/新 timeline 开始，按真实事件顺序 observe，span 内图连通、边界 detach。`updates` 只计真实成功 Adam step，skip 不计入，最多尝试 2×updates。首次继承旧权重必须 `--recovery-mode fresh_optimizer`（保留权重/累计训练计数来源，重建课程 Adam、游标、RNG）；此后默认 `exact_resume`，必须匹配 tokenizer、源码 SHA、数据、调度、AMP、LR/warmup、Adam 身份。当前 2,828 行 / 99,283 事件 / 48,327 监督目标 / 2,828 个整行 `conservative_full_history` span、最长 54 事件（sha `c85a9ce7…`）；数据资产（§2）：tokenizer `tools/tokenizer_128k.json` 10,180,175 B；`train_with_cot.jsonl` 98,837,514 B；`corpus_batches/foundation_fourdomain_clean_20261019/train_blocks.npy` 20,237,713,536 B（mmap 保留原 dtype；旧代码逐行转 int64 曾把 20.24 GB 涨成约 40.48 GB+123 万对象，已修）；`eval/entity_holdout.json` 24 probes/36 events/6 sessions、由代理手写、无独立人类语义认证；当前课程 0 个显式 copy_sources 标签（copy 目标未训练，不能把接口当已闭合来源监督）。

**准入实测**（`LOCAL_TRAINING_READINESS.json` 2026-12-18 读取）：`ready=false`、`status=BLOCKED`、`training_started=false`、`hardware_probe=null`、`all_objectives_ready=false`、`source_only_preparation=true`；唯一 blocker `current_full_history_hardware_probe_pending`。缺的是当前源码/数据/深度/AMP/设备匹配的真实 GPU 资源极值探针回执 + 有界真实训练/保存/恢复；没通过前不得用 tiny、本地 Teach、旧探针或旧 readiness 绕过。

**A1–A19（§3.0.1，目标定义≠已在正式课程执行）关键条**：A1 stop 每个位置标签=next token is EOS；A2 训练/推理共用 `self_readout`；A3–A4 记忆 K 带内容+观察顺序+有效时间+来源（单位范数、0.1 有界幅度）；A6 copy 与读取共用归一化 query/K、温度 0.07；A7 只有明确 `copy_sources` 才监督来源（无标签时优化语言/stop，不用 token 相同推断来源）；A8–A9 原序事件逐 token 推进、无 prefill/重排，无监督事件也推进状态；A10 按 `credit_spans` 信用区间，未声明时整行一个 span；A12 绝对半径 state 1024 / drive 32768 / content 4096（按真实 checkpoint 实测 content max 1276 / drive 11935 / state max 349，留 ≥1.5×）；A13 正式训练器是唯一课程 optimizer 所有者，runtime 不 step/zero_grad；A15 课程 checkpoint 只在完整 update/整行边界保存，完整 Adam/RNG/cursor 合同可 exact resume；A18 `ACTIVE_RECALL_SUPPORTED=False`（只有候选内多拍读取，不是主动回忆）；A19 local/recalled 分段 mask 内各自归一化，空段全零、仅一段可达该段得全权。`§3.0.2` 自己声明：源码修复**尚未正式重训**，旧权重四条件 0/6 仍是失败基线；接口/测试通过只能证明合同，不能证明学习成功。

## 结论与留下的资产（语义层）

**本卡能负责的语义结论只有一条，而且它是这个项目最重要的一句话**（`README.md:10`）：

> **接口与检查通过不等于模型已学会，也不证明最终目标必然实现。**

这句话在磁盘上有**实测反例**（本卡不重复其数字，只指向）：

- `binding_accuracy = 1.0` 其实是 **anchor off-by-one 的复制任务**：正确 anchor 上 trained **0.3038** vs chance **0.3049**、held-out **0.1282** vs **0.2628**；该数字**不能引用为绑定成功**。
- `depth_classifier` 先验是**负结果**：32.81% vs 多数类 35.16%，配对锚点上 prior 与 quota 逐个重合（prior−quota = 0.00），**且无 holdout**（拟合与评分用同一批滚动数据）。
- foundation 能力尺子读数 **47.6% vs 随机 45.9%**，但**低于 51.4% 的 strong blind floor** ⇒ 不构成能力证据。
- 另有：训练文档与 `pretraining.py` 漂移（LR loss floor、plan 重写、词表 CE）；**`plan.json` 会被训练器重写 ⇒ 它不是手工维护的不可变输入**。

**2026-10-28 语言基线（`CODE_LOGIC_AUDIT.md`、`PROJECT_ROADMAP.md`）**：同一 active F 上固定 15 题（延迟回忆/换说法/跨情境组合各 5）字面命中 **0/15**、三组各 **0/5**、15/15 触发重复诊断；最后一题生成 40 token 全为 id 4330 的 `+`，stop 概率 1.83e-26–3.22e-26。第 23–25 条连续关系课（木块在盒子里 → 钥匙在抽屉里 → 它=书）各沿同一 F 做一次真实 backward/Adam 并写 Memory：实际 F token 106/95/86，global_step 2,120,177→2,120,179，Memory v15→17，rows 22→25；第 25 课后不同题面自由回忆输出 40/40 个 id 3318 的“说的”，copy gate 0.99466–0.99856、copy 占最终概率 98.68%–99.67%、stop 7.56e-26–1.43e-25，recalled bank 已含第 24 条“钥匙在抽屉里”却仍复制最近反馈的元语言短语。⇒ **召回到达 ≠ 组织成答案；工程闭环 ≠ 语言能力**。`CODE_LOGIC_AUDIT.md` 记录的目标 6 项缺口（自主决定认知动作、跨进程信用图、完整来源监督、长期资源上界等）仍未闭合。

⇒ 这些都在 `exp-ext-brain3-eval-instruments` 卡里带证据（memory topic 文件:行 与 `tools/binding_holdout.py` 实体被逐字抢救）。

## 坑与教训

1. **评估器本身是最大的风险面**：三类高估（复制任务报 1.0、先验负结果当有效性、低于强盲基线当达标）都不是模型的问题，是**度量口径**的问题。**在相信任何 Brain3 读数之前，先看它有没有 holdout、有没有捷径对照、有没有与强盲基线比较。**
2. **同一批数据既拟合又评分 = 无效**（depth 先验那条：无 holdout）。
3. **"可重写的输入"不是契约**：`plan.json` 会被训练器改写 ⇒ 把它当不可变协议会让复现失败。
4. **历史结果不授予当前资格**（`README.md:16`）—— 归档的测试/探针/状态一律不能用来声称当前能力。
5. **唯一实现 + 禁止并行分支**：这条纪律让"打补丁绕过"不可行，但也意味着**任何改动都必须直接改唯一实现并冻结验收**。

## 待办 / 可清理项

- `history/2026-10-26/delivery/` 与 `docs/history/` 只作溯源（**仅建议**，不要当重复资料清掉）。
- `checkpoints/brain3.pt` 是**唯一模型本体**，不是可重建产物 ⇒ 不能当缓存删。
- 该分支**不建议删除**：`deletion_readiness: keep`。已读文档与可复制文档都已进 `code/ext-bayesian-brain/`；若要将来释放 6.4GB 模型本体，必须先有明确的外部备份/迁移决策（本库不承载二进制权重），并把训练/交付需要另行处理（本卡不代替）。

> **删除就绪度口径**：`D:\贝叶斯大脑` 能否删除以本卡为准（本项目唯一 project 卡），当前 **`keep`** —— 唯一模型本体 `checkpoints/brain3.pt` 6.40GB 不可由卡或代码重建（同时项目仍在活跃改写、统一课程待硬件准入）；文档细节已读并部分逐字进 `code/`，但删除会永久丢失模型本体与未抢救的 111 个源码/84 个 tools。

## ★ 原理（它为什么这么做 / 机制是什么）

**一个模型、一个 checkpoint、一条连续思想时间线；深度 = 内部 tick，事实在外部记忆，规则在权重**（`D:/贝叶斯大脑/README.md:3`）—— 即"不用外部条件触发器替代模型能力"：能力必须长在同一个 F 的同一条状态时间线上。

## ★ 参考了什么

- **模型与训练契约（本仓自持）**：`D:/贝叶斯大脑/docs/BRAIN3_ARCHITECTURE.md`(90,914 B，唯一设计文档)、`docs/PROJECT_ROADMAP.md`、`docs/UNIFIED_TRAINING_PLAN.md`、`docs/CODE_LOGIC_AUDIT.md`。
- **负结果判据的来源（外部记忆库）**：`C:/Users/<user>/.dsh/memory/topics/brain3-binding-accuracy-off-by-one-copy.md:11`、`…/brain3-depth-prior-negative-result.md:11`、`…/brain3-foundation-eval-ruler-caveats.md`、`…/brain3-training-docs-drift-from-code.md`、`…/brain3-plan-json-trainer-rewrites.md`。
- **论文/上游仓库**：**未记录**（本仓未声明其实现基于哪篇论文或哪个上游）。
