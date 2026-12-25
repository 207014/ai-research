# 小梦 Brain3 唯一设计文档

> **本文件是项目唯一架构/训练设计来源。**
>
> 施工顺序、WIP 和完成状态只看 `docs/PROJECT_ROADMAP.md`；实现历史只看 Git；运行时模型只认 `checkpoints/brain3.pt`。其他研究说明、旧架构稿、旧状态文件均不具有权威性。
>
> 当前统一课程与连续运行合同以 §3.0.1–§3.0.4 为准。旧课程状态、实验过程与过时入口已移至 [历史区](history/README.md)；正文保留的带日期测量只解释设计缘由，不代表当前模型表现或运行指令。

## 1. 总原则

小梦只有一个连续认知体：`brain3.block_lm.Brain3BlockLM`。所有语言、推理、图像、音频、后续记忆与自主学习能力都必须进入同一个认知状态并经过同一个共享认知算子 F，不能通过 MoE、专家路由、第二套答案网络或并列 runtime 获得能力。

项目只有一个当前状态：`checkpoints/brain3.pt`。训练、运行、结构增长都围绕这一份 checkpoint 原地推进。源码历史由 Git 管理，不通过 `_old`、`_new`、`v2`、`latest`、`best` 等并列文件表达版本。

公开运行入口只有：

```python
import brain3
runtime = brain3.load_current()
```

公开训练入口只有：

```powershell
.\train_current.ps1 -Action Status
.\train_current.ps1 -Action Train
.\train_current.ps1 -Action Retire
.\train_current.ps1 -Action Expand
.\train_current.ps1 -Action Recalibrate
.\train_current.ps1 -Action Rebirth
.\train_current.ps1 -Action Repair
.\train_current.ps1 -Action Context
.\train_current.ps1 -Action FullExposure
.\train_current.ps1 -Action PromoteMemory -GraduationEvidence <receipt.json> -MemoryStore <memory.db>
```

`Expand` 不是第二条训练主线；它只允许在当前 Foundation course 已正式完成/退役且 frozen confirmation guard 通过后，对唯一 `brain3.pt` 执行一次函数保持的内部 F 扩容。当前正式规格固定为 `2 × (4096→16384→4096)`、出生 `cognitive_growth_gate=0`。历史 recovery 曾按 frozen held-out 证据逐档开放；2026-10-17 的正式 `FullExposure` 交接在 mismatch/address 完成后终止该慢速 admission，继承同一权重/Adam/RNG/cursor 并把 cognitive gate 固定为1.0，以全容量基线直接训练深循环。`Recalibrate` / `Rebirth` 仍只处理各自历史结构恢复语义，不创建第二模型。

### 1.1 设计意图：为什么是这样，而不是别的样子

代码告诉你现在是什么样。这一节告诉你**为什么不是别的样子** —— 因为一个只读懂了代码、没读懂意图的人，会做出看起来合理、却违背当初设计理由的改动，而这类改动在单一 checkpoint、不可分叉的架构里代价极高。

每一条给出四样东西：**决定 / 为什么 / 已被否决的替代方案（带数字）/ 要改它必须先有什么证据。** 已被否决的路线不代表永远错，只代表**在没有新证据之前不要重提**；本项目历史上多条路线的复活都因为新证据出现。

#### 1.1.1 一个认知体、一个 checkpoint、一个入口

- **决定**：所有能力（语言、推理、图像、音频、记忆、自主学习）都必须进入同一个 `ThoughtState` 并经过同一个共享算子 F；全项目只有 `brain3.pt` 一份权重；公开入口只有 `brain3.load_current()` 与上面列出的 `train_current.ps1` 正式动作。
- **为什么**：这份设计的赌注是"认知体是连续的，不是若干专长模块拼起来的"。一旦允许第二条主线、允许分支模型，"同一个意识体在成长"这句话就失去物理对应物，后面所有"这个能力真的学会了吗"的判断都失去意义。单一 checkpoint 同时让"能力只能来自训练"这件事无法被绕过 —— 权重之外没有第二个可以塞答案的地方。
- **已被否决**：MoE / 多专家认知体；按能力分开的 answer network；working/latest/best/candidate 并存；用调用处兼容分支维持两套语义；旧 `HardEpisodeLedger` / `Brain3EpisodicRuntime` 作为正式 runtime；Fusion 作为第二项目。
- **要改需要什么证据**：目前没有。

#### 1.1.2 递归深度是时间轴，不是层数

- **决定**：1/2/4/8/16 拍是**同一个 F 在时间上反复展开**，不是六套网络，也不是六个专家。思考深度靠时间获得，不靠不断加深参数层数获得。
- **为什么**：这直接决定了"更聪明"和"想更久"是两件事。如果深度靠加层实现，那么每一拍都要付一份参数代价，"该不该多想"就变成了架构问题；靠时间展开则让深度变成**可以按样本动态分配的计算预算** —— 这正是 §7.0.4 深度分类器能够存在的前提。
- **已被否决**：把"更多拍"直接等同于"更聪明"（明确列在 §13 禁止方向里）。实测也支持这个否定：多拍 PPL 并不单调，深拍在困难样本上更好、在简单样本上更差；16 拍 PPL 仍显著劣于 1 拍，quality-compute 曲线倒挂。
- **要改需要什么证据**：需要一个让"深度"能脱离时间展开而存在、且收益大于其参数代价的对照实验。

#### 1.1.3 知识不进权重，进记忆层

- **决定**：Foundation 不以"把更多具体事实压进慢权重"为目标。事实、日期、数值、事件、可更新知识留给 Memory Pretraining，以 Evidence / Knowledge 形式训练同一个 F 的读取、记忆、检索与使用。
- **为什么**：这份设计的赌注是**慢权重只该装规律和语言能力，不该装可更新的知识**。可更新的知识放在权重里必然过期，而且过期之后没有任何机制能改它。放在记忆层里，它可以被修订、可以被溯源、可以按因果边界被检索。
- **这条原则的直接推论（容易踩）**：**不能用"模型见了多少 token"来衡量知识容量**，也不能用 GPT-6 级别的 token 量级来衡量本项目。同理，**自然语料的 raw PPL 不能单独批准 Foundation 毕业** —— 因为在记忆未开时强迫 PPL 极低，等于反向鼓励 F 用慢权重硬背本该由 Memory 承担的事实（§7.0 明文）。
- **已被否决**：用常规模型 token 量级当标尺（2026-10-17 校正）；用 raw PPL 绝对值（≤5/≤8）当毕业硬门槛（已废除，改为趋势 + 受控能力）。
- **要改需要什么证据**：Memory Pretraining 跑通，且 `memory-off / normal / shuffled` 三路对照证明记忆带来的是真收益而不是换一种背法。

#### 1.1.4 当前上下文记忆与长期记忆是两个东西，token-identity 地址是 Foundation 的权宜之计

- **决定**：`DynamicContextMemory` 是**当前输入范围内**的瞬时因果 K/V，不是长期记忆。它的 key 由 token/context representation 经共享 key 映射形成，value 保持 next-token identity 语义，bank 一次构建、多拍只重算 query，只允许 s<t 的因果读取。Foundation 用**快速 token-identity addressing**；**上下文化寻址（contextual recalled bank）正式学习放在 Memory Pretraining**，用当前 F 对历史 Evidence 做 causal contextual re-encoding 来解决同 token 撞址。
- **为什么**：token-identity 地址有数学上无法回避的缺陷 —— 相同 token 在不同语境中 key 完全相同，扩大宽度或只增强 Query 都不能消除这种 exact collision。但它在 Foundation 阶段是**正确的权宜之计**：Foundation 的目标本来是先把语言能力练出来，训一个上下文化地址需要一套 Foundation 目标从不奖励的信号。
- **已被否决（均为 held-out 实测）**：
  - 把 Foundation local query 改成 `Q(state + content)`：8 拍相邻检索 argmax 变化率从约 **26.4% 降到 22.1%**（轨迹更稳），但 8 拍 PPL 从约 **50.28 变成 52.03**。**检索轨迹更稳定 ≠ 语义更正确。**
  - 未适配的 causal-context key 影子混合：即使只加入 **5%** 也降低当前 held-out。
  - 删除 `+mem`、强制语义锚 query、未训练的 contextual local key：均未晋升。
  - 新增第二认知网络 / 专家 / 并行模型来解决撞址：违反 §1.1.1。
- **⚠️ 尚未兑现的部分（2026-10-17 实测）**：记忆接口把上下文地址做对了（同一 token 在两个语境下拿到不同 key，且老地址逐位相同作为对照被钉住），但**模型学出来的分离度极弱** —— 真实 checkpoint 上，同一 token 在两个语境下的上下文化 key 与 token-identity key 的**余弦为 0.96**，单位向量上平均绝对差仅 **0.0127**。即语境目前只贡献约 **4%**。原因可查：`context_identity_bypass=True` 且 identity residual gate 范数 1.12，编码器可以靠词身份偷懒，而 Foundation 目标从不奖励"用上下文寻址"。**结论：机制在、因果正确，但"上下文真的参与了寻址"还没有被训出来。** 这是 Memory Pretraining 必须盯住的量，基线就是 0.96。

#### 1.1.4.1 深度、收敛与发声停止的边界

`adaptive_think` 和 `DepthController` 提供有界思考与收敛诊断；一次预算耗尽只结束该次调用，状态可以继续。收敛、预测正确和继续计算有收益是三个不同问题，不能互相代替。

真实未来标签可以在训练或事后评价中衡量额外计算收益，不能作为当时推理的输入。未来真实收益尚不可知，并不能推出模型无法学习预测期望收益。现有深度仪器仅承担其声明的诊断职责，模型自主预算策略仍需同一 F 的学习合同和独立证据。

当前统一课程的 stop 只监督下一 token 是否为 EOS，结束的是发声片段；它不接受旧 Foundation 深度充分性标签，也不表示主体终止。2026-10-18 的具体读数和过度推断已移至 [历史设计记录](history/2026-10-26/DESIGN_RECORDS.md)。

#### 1.1.4.2 主动取证 → 验证经历 → 抽象巩固：历史沙盒方向（2026-10-18，非当前已实现能力）

2026-10-18 的独立研究沙盒提出并测量了两条路线的一个候选闭环：**在线阶段由同一个 ThoughtState 决定下一拍去读哪条证据；离线/长期阶段只重放已经被 verifier 确认过的经历，让可复用结构在同一个 F 内形成并逐步接管。** 这不是第二模型、不是 agent 群、不是 MoE；动作策略直接复用现有 `query → memory bank` 寻址，抽象仍属于同一个 F 的内部结构增长。该段只保留设计理由和边界，沙盒读数与历史实现不构成当前能力证明。

联合机制按时间顺序定义为：

1. **主动取证**：第 t 拍根据当前 `ThoughtState` 对因果可见的 Evidence 产生地址分数，选择“下一条读什么”；深度的价值来自每拍能够获得新信息，而不是单纯重复 `F(F(...F(S)))`。
2. **逐拍验证**：训练时 verifier 可以给出“这一拍应该读哪条”和“证据是否已经足够停止”的标签。标签只负责信用，不作为推理时答案输入；推理时仍由同一个 F 的 query 自己选读。
3. **可靠经历进入 replay**：只有 verifier 确认过的取证轨迹才进入后续巩固；自我循环/只重放自己已经会的输出不算新信息。
4. **抽象巩固/出生**：重复经历若可被更短、可复用的结构解释，则允许在 F 内以函数保持方式形成新结构；出生时对旧输出为零，随后由训练证据逐步接管。具体事实仍留在 Memory，进入慢权重的是规则/结构。
5. **反证门**：不能因为几条样本碰巧一致就固化规律。候选抽象必须继续主动读取最能反驳自己的证据；随机/不可表达规律应被拒绝，而不是“强行顿悟”。
6. **证据后撤**：当内部结构已经能复现被验证经历时，逐步减少外部证据；如果撤证据后未见组合仍保持正确，才算“从背到会”。以后同类问题可以少读甚至不读，释放出来的拍数再用于更高层新问题。

这套闭环的当前沙盒证据（**仅方向性，不是生产结论**）：30 个证据节点、5 次读取预算、3 条发现 + 2 条反证门；学习到的 action 链在 30 个起点上连续 5 读 **100% 正确**。对 `x+y / xy / 2x+3y / x²-y² / xy+x` 五类可表达结构，action 路线抽象出生率 **100%**，撤掉外部证据后未读组合 **100%**；同预算的非自适应随机 5 读完整出生/撤证据成功率平均约 **4.92%**；随机不可表达映射被 action 反证链 **100% 拒绝，0% 错误出生**。第一版“任意三条样本即可唯一识别”的实验里 action 没有优势，该负结果保留：**证据便宜且随便读都够时，不应为了 action 而 action。**

**沙盒实现决定**：`Brain3BlockLM.cognitive_step` 保留旧 `soft` 读取为默认语义，并新增显式 `hard / teacher` 取证模式。`hard` 前向只使用一个证据项，但梯度仍回到原 query/addressing；`teacher` 由 verifier 指定本拍读取项并暴露同一 query 的 action logits，用逐拍 CE 训练。可选 `cognitive_stop_head` 只产生辅助 stop logit，零初始化出生且默认关闭，因此旧 checkpoint 参数集合和默认 forward 不变。逐拍监督由 `brain3.cognitive_actions.verifier_action_loss` 计算；它不是第二网络。是否进入当前统一课程，仍须通过 §3.0.2 的真实训练和负对照证据。

**阶段纪律**：这次改造只建立同一个 F 的动作接口和函数保持迁移能力，**不等于提前宣告 Memory / Reasoning / Structural 阶段已经完成**。该段记录 2026-10-18 的 Foundation 沙盒；实际阶段以 §2 的检查点元数据为准。任何相关正式交接仍须提供函数保持、迁移、真实学习和负对照证据，不能用旧沙盒读数代替。长期记忆读取仍受 `LearningStage` 门控。

#### 1.1.5 因果纪律：store 故意保持笨，权威在训练进程



- **决定**：长期记忆不是第二个神经网络，而是**唯一 F 外部的因果 Evidence / Knowledge 状态**。七条核心原则：durable truth 存 source text/tokens/provenance/time/revision；latent vector 是可重建 cache 不是永久真相；**ingest ≠ observed ≠ readable**；任何 prediction 只能读因果边界之前已 observed/committed 的 Evidence；store 只有一个 monotonically advancing latest state；最多一个不可被正式 runtime 读取的 staging transaction；不允许 memory branch / alternate future。
- **为什么这么设计**：**这套纪律的保证不来自模型自觉，来自代码。** 每一条都由 store 强制 —— ingest 只写 `evidence_objects` 不产生任何可检索 posting；只有 commit 才把暂存整份复制成正式版本；官方读（`transaction_id=None`）永远看不见暂存；`observed_at <= observed_through` 对已提交和暂存两条路径同样生效；引用未观测证据的 claim 一律 fail-closed；提交失败后 latest 不动且无物变可读。
- **⚠️ 一个刻意的信任边界（不要当 bug 修）**：`observed_through` 这个因果边界**由调用方自称，store 内部不做交叉校验**（版本表里其实存着每个版本的 `training_cursor`，但检索时不查）。这与 `_support_visible` 的 fail-closed 姿态相反 —— 结构变更宁可全拒，时间门却全放。**这是设计上的信任边界，不是漏洞**：让库保持可预测，"现在算不算过去"只有一个权威（正在训练的那个进程）。真要补一道钳制，等于引入第二个权威，那是语义决定，必须先回答"库拿训练位置当权威"这个新问题。
- **已被否决**：给 store 补 `observed_through` 上界钳制（**未做**，理由同上，属语义决定）；以 latent vector 作为永久真相；多版本 / 分支 / alternate future。
- **要改需要什么证据**：一个能同时保持"store 只认训练进程给的边界"和"接错线的 trainer 也无法越界"的设计 —— 目前只满足前者。

#### 1.1.6 结构增长要有证据门禁，知识量增长不触发扩容

- **决定**：结构增长的唯一目的，是给同一个 F 增加**确有必要的认知容量**。知识量增长本身不自动触发 widening。增长不等于扩大外部状态宽度：如果 4096D ThoughtState 已足够承载状态，优先在 F 内增加非线性变换容量，避免同时膨胀 128k embedding / lm_head。唯一正式扩容规格 `2 × (4096→16384→4096)`，出生 `cognitive_growth_gate=0`。
- **为什么**：把"知识变多了"当成"模型该变大了"，是把可更新的东西放进不可更新的地方 —— 和 §1.1.3 直接矛盾。所以门禁是：**只有长期证据证明约 403M F 构成明确能力瓶颈，才允许再次结构增长。**
- **已被否决**：
  - "加宽内部认知 F hidden 16384→32768"（2026-10-17 提出并**撤回**）：它满足"知识不进权重"和"内部 F 不增加 0 拍 dense 语言容量"，但**违反证据门禁** —— 当前没有证据表明 F 容量是瓶颈，16 拍 PPL 仍显著劣于 1 拍、quality-compute 曲线仍倒挂，此时加倍属于提前下注。
  - 因知识库增大而自动 widening F（明文列在 §13）。
- **要改需要什么证据**：一份能把"瓶颈在 F 容量"和"瓶颈在别处"区分开的对照，而不是"我觉得不够强"。

#### 1.1.7 已被实测否决、不得重复尝试的路线

以下每条都有数字。**新证据出现时可以重提，但必须先说明新证据是什么。**

| 路线 | 实测结果 | 结论 |
|---|---|---|
| TF32 训练算术 | 语言中位步时 0.1822s → 0.1822s，零变化；该步已约 82 TFLOPS，约为 5090 FP32 峰值的 78% | 语言步瓶颈不在 GEMM 算力 |
| CUDA Graphs 消除 kernel 启动 | 启动开销约 6ms / 该步实测 340ms，占 0.5–2% | 真正开销是 16 拍串行权重搬运，graphs 管不了 |
| 把 local query 改成 `Q(state+content)` | 8 拍 PPL 50.28 → 52.03 | 检索更稳 ≠ 语义更对 |
| 5% 未适配 contextual key 混合 | held-out 下降 | Foundation 不切 contextual local K |
| Adam denominator 复用 | Language 1.197→1.210s、Reasoning 1.366→1.401s | 慢 1–2%，不值得 |
| `dense_chunk_tokens` 可调 | 1024/2048/4095 目标 chunk 中位 0.759/0.699/0.689s | 固定 4095，只改调度不改语义 |
| `new_lm_head_grad_norm` 逐步遥测 | 删除后 Language 1.237→1.197s | 只减诊断成本，不改 loss/gradient/clipping |
| 32 拍成为常规训练负载 | 每拍都做 128k 词表读出 | 先等稀疏深度读出或 16 拍快速收敛 |
| 128k → 32k 词表 | 多出的 9.6 万词元并非"外语"，英文用掉其中 **39.4%**、代码 **28.5%**、数学 **20.4%**（多为 `his`/`her`/`sqrt`/`boxed` 等英文虚词与 LaTeX、代码标记）；砍到 32k 后英文覆盖率掉到 60.6%、代码 71.5%、数学 79.3% | 不能砍。唯一有实测支撑的缩法是 49,152（参数 −43%，四域覆盖 ≥99.07%，代价是中文每词元字符 1.565→1.284） |

#### 1.1.8 已知但**尚未找到记录理由**的地方（待补，勿凭直觉改）

下面这些是代码里写死了、文档里查不到"为什么是这个数"的量。它们今天被原样继承，**不代表已被论证**。谁要动它们，先补出理由或补出证据。

- `multi_depth_reasoning_loss` 的深度权重 `1/(1+0.23i)`、`protect_early=0.12`、`tolerance=0.10`。
- 上下文混合器 512 通道，以及 `context_identity_bypass=True` 与 identity residual gate 的分工；这些值沿用当前 checkpoint，历史迁移理由见归档记录。
- 当前 `mismatch_observed_dim=4096`；历史材料中的 64 维观察口径已被后续恢复配置取代，不得作为当前参数。
- 推理 anchor 数量 32 与 8×4-token 连续因果窗口的排布。
- 能力组 guard 0.025 与单来源灾难上限 0.10 的来历（现行值由 owner 于 2026-10-17 的 LR 决定相关讨论中沿用）。
- 深度仪器 `hidden=32 / lr=3e-3 / telemetry_every=16` —— 2026-10-17 首次使用，尚无校准依据。

## 2. 当前模型状态

唯一运行与续训资产为 `checkpoints/brain3.pt`。恢复现场见 `docs/CHECKPOINT_BASELINE_METADATA.json` 与 `docs/LOCAL_TRAINING_READINESS.json`，后续状态随同一 checkpoint 推进；旧课程号和旧云端计划不能覆盖它。

历史本地恢复基线：`learning_stage=dialogue_posttraining`，global step **2,120,175**、seen tokens **8,092,675,029**，严格结构核对为 **1,547,662,155** 个参数。该阶段字段是历史检查点身份，不证明相应能力已经学会。当前唯一活跃 checkpoint 已沿同一 F 完成第 23、24、25 条本地教学更新，状态为 global step **2,120,179**、seen tokens **8,092,675,412**；三课实际进入 F 的 tokenizer ID 数分别为 106、95、86，Memory version 为 17，教学 rows 为 25，checkpoint SHA-256 为 `e80b4ecfd61d7a9e8245ed81a9207b6fe9273fdaa11c79ee9a9630efc68fd5bb`。`seen_tokens` 保留正式训练旧账本与本地教学增量的历史混合口径；本地教学回执从提交 `77b0301` 起单独标明本课实际进入连续 F 的 `runtime_advance_tokens` 数量，不把旧历史静默重算。上述数字描述当前状态和持久化事实，不把一次更新写成语言或 通用智能 证据。

- vocabulary：128,000 BPE，唯一模型分词器 `tools/tokenizer_128k.json`；
- ThoughtState / cognition width：4096，convolution channels：512；
- causal dilations：1、2、4、8、16、32；residual dilations：65、128、256、512、1024，receptive field 4097；
- 配置默认 ticks：4，reasoning anchors：32，单拍时间语义 0.05 秒，Liquid tau 范围 0.02–1.0；这些不替代当前课程的显式预算；
- 共享语言读出：4096 → 128,000；内部 F 含两块 `4096→16384→4096` residual 变换；
- 恢复配置中的 `growth_gate`、`mismatch_full_weight`、`address_repair_gate`、`cognitive_growth_gate` 均为 1.0；具体参数结构与出生历史保留在唯一检查点中。

### 扩维与恢复合同

结构动作只在当前课程安全暂停并满足相应入口条件后作用于唯一 checkpoint，保留成熟权重、Adam、RNG、数据位置和身份；通过可恢复事务原子发布，重入只补齐已提交事务，不能重复初始化。新坐标的矩和独立年龄从零开始，成熟区域不得凭空重置或臆造年龄。

Liquid 的 legacy/full mismatch 插值、Q/K 零出生修复和内部 F 全暴露各保留其明确迁移语义。`inverse_gate` 不再是当前训练实现。mismatch/address 完成后的 FullExposure 交接固定内部 F gate=1 并重建冻结基线，不以旧低 gate 基线的瞬时恶化自动降 gate。这里说明 Foundation 恢复机制，不把当时的深度比例、固定 LR 或验证间隔当成当前统一课程默认值。

上下文扩容通过出生函数检查和新投影真实反传检查后发布，保存数据位置、旧区域年龄和冻结来源身份。历史课程参数、迁移读数及失败原因见 [历史设计记录](history/2026-10-26/DESIGN_RECORDS.md)。

## 3. 单一认知体 F

Brain3 的认知核心由以下连续路径构成：

1. `DilatedTextEncoder`：严格因果、仅左填充卷积编码；基础栈后接零出生的 residual dilated stack（当前512 channels），使 dense Language Step 可覆盖完整 4096-token block；
2. `pre1`、`pre2`：两个独立 D→D 非线性层；
3. contextual addressing：`query` + `DynamicContextMemory.key/value/output`；
4. recurrent dynamics：`FastLiquidReasoningCell`；
5. internal cognitive residual capacity：当 checkpoint 已完成本轮扩容后，同一 F 内串联两块共享的 `4096→16384→4096` residual nonlinear block；它们不改变 ThoughtState 维度，不是专家，也不是第二套模型；
6. persistent `ThoughtState`；
7. 唯一 `lm_head` 输出词表 logits。

语言路径和推理路径不是两个模型，而是同一个 F 的两种计算视图。可塑神经元也属于同一 F，输出零出生；已有 Foundation 巩固路径从验证经历回放中学习，并考察撤掉检索后的表现。这不代表当前统一训练已经执行该巩固流程。

### 3.0 现行统一计算图

```mermaid
flowchart TD
    TXT["文本 / 128k BPE"] --> EMB["Embedding 4096D"]
    RGB["RGB"] --> SENS["Brain3SensoryEncoder"]
    PCM["PCM / Audio"] --> SENS
    EMB --> CTX["512-channel causal context mixer\nRF=4097"]
    EMB --> ID["4096D identity residual gate"]
    CTX --> MERGE["context projection + identity residual"]
    ID --> MERGE
    MERGE --> PRE["pre1 / pre2"]
    PRE --> LANG["Dense Language path"]
    PRE --> ANCH["Sparse causal anchors"]
    EMB --> BANK["current-context causal K/V bank"]
    ANCH --> STATE["ThoughtState"]
    BANK --> F["共享认知算子 F\nQuery + Context Memory + Liquid\n+ internal cognitive residual blocks"]
    STATE --> F
    F --> STATE
    F --> HEAD["唯一 shared lm_head"]
    LANG --> HEAD
    SENS --> STATE
    HEAD --> OUT["128k token logits"]
```

图中 recurrent 回路表示同一个 F 在时间轴上反复调用；1/2/3/4/6/8拍不是六套网络，也不是六个专家。RGB/PCM 只作为 sensory observation 注入同一个 ThoughtState/F。

## 3.0.1 统一模型定义（2026-10-26 执行方案 A1–A19）

本节是当前后训练模型的正式定义，取代此前实现中互相矛盾的口径。核心承诺：同一个 F、同一条真实状态时间线、同一种可区分记忆表示、与实际行为一致的学习目标、可追溯更新与恢复语义。

| 编号 | 已落实的定义 | 代码位置 |
|---|---|---|
| A1 | stop 在每个输出位置都有正负标签：下一 token 为 EOS 才为 1；训练与发声时点一致 | `brain3/block_lm.py` self readout；`brain3/continuous.py` stop loss |
| A2 | 训练和推理共用 `self_readout`（包含 stop 与 self-correction），不各调用一部分 | `Brain3BlockLM.self_readout` |
| A3 | 内容 + 观察顺序 + 有效时间 + 来源进入同一个记忆 K；元信息是单位范数、0.1 有界幅度 | `brain3/memory_interface.py` |
| A4 | 不再用 0.1×sqrt(2048) 的时间基；元信息幅度有绝对上界 | 同上 |
| A5 | bank/ThoughtState 的 copy/recall 字段贯穿 attach、carry、refresh、detach、clone、snapshot/restore | `block_lm.py`、`continuous.py` |
| A6 | copy 与读取共用归一化 query/K 和明确温度（0.07） | `block_lm.py` |
| A7 | 无来源标注时优化语言/停止目标；明确 copy_sources 才监督指定 evidence/token position 的注意力质量与 copy gate，不能用 token 相同推断来源 | `continuous.py`、`reasoning_training.py` |
| A8 | 删除按答案内容清 state 和随机 dropout；连续状态只在真实事件时间线上推进 | `continuous.py`、`reasoning_training.py` |
| A9 | 原序事件消费：禁止 prefill、重排、未配对 user 前移；无监督事件也推进状态 | `reasoning_training.py` `memory_event_stream`/`consume_memory_events` |
| A10 | 按 `credit_spans` 声明信用区间；未声明则整行一个 span 并记录来源；区间内图连通、区间结束才更新 | 同上 |
| A11 | 实体主路径逐 token 提交真实状态；训练和生成共用 `token_step`；EOS 保留 state/query/history | `block_lm.py token_step`、`continuous.py _response_forward`/`say_turn` |
| A12 | 绝对范数约束：state_radius=1024、drive_radius=32768、content_radius=4096（按真实 checkpoint 实测 content max 1276/drive max 11935/state max 349 标定，均留 ≥1.5 倍余量）；history_mean 用 β=0.9 的固定 EMA | `block_lm.py` config/cognitive_step |
| A13 | 正式课程训练器是唯一课程 optimizer 所有者；runtime 不 step/zero_grad/clip。唯一公开入口 `train_current.ps1` 的 `-Action Teach` 是显式本地教学例外：同一进程只持有一个单次更新 optimizer，只改同一 F 的动态坐标，不并发、不计入课程更新/硬件准入；任何课程更新仍只由 trainer 执行 | `reasoning_training.py`、`continuous.py`、`train_current.ps1` |
| A14 | autocast 包住真实 replay forward/backward；计数只在实际成功 step 后增加 | `reasoning_training.py` |
| A15 | 实体快照保存完整 live state 与 store 身份；课程 checkpoint 仅在完整 update/整行边界保存，临时库已销毁、live_state=None，下一行明确 fresh timeline/empty store；保存 Adam/RNG/cursors/数据与源码合同并 exact resume | `checkpoint.py`、`reasoning_training.py`、`continuous.py` |
| A16 | 结构化规则诊断；已识别的旧值/否定/冲突/部分清单/范围单端不判通过。关系顺序、集合额外项与日期事件绑定不能靠词组共现证明，字面满足时标记待语义复核；所有自动结果均不自称语义认证，复读和长度只作诊断 | `tools/eval_structured.py` |
| A17 | 六题只作开发诊断，不再用于挑 checkpoint；冻结 holdout 缺失时明确 `holdout_missing` | `tools/run_entity_eval.py` |
| A18 | **本版本只做“候选内多拍读取”**：每轮一次外部候选选择，内部 ticks 重读同一 bank；不能把新 query 带到初始候选集之外。`ACTIVE_RECALL_SUPPORTED = False`，报告不得称主动回忆 | `memory_interface.py` |
| A19 | local 与 recalled 各自只在可达位置内归一化；仅一段可达时该段获得全部注意力质量，不受 recall gate 的饱和端点影响；两段均不可达时注意力为零；action、argmax 与 confidence 共用可达边界 | `Brain3BlockLM.cognitive_step` |

状态与驱动的幅度是**绝对半径投影**，不是相对 RMS 归一；content 超界会明确报 `ContentOutOfBounds`，不会静默继续。

## 3.0.2 2026-10-26 执行状态（重要）

- 本文件 3.0.1 的 A1–A19 定义是**目标定义**，不等于全部已在正式课程执行路径中生效。
- 旧路径训练的实际记录：memory 课程 terms 仅有 dialogue；无监督事件仅 refresh 上下文；训练/生成事实提交时点不同；恢复 cursor/Adam 断开。详细证据和修复状态见 `docs/history/2026-10-26/HISTORY_20261026.md`。
- `d6f62d8` 是前次修复的历史节点。继续读代码后仍发现首事件跳过 F、cue 未完整消费、回答丢失 timeline、checkpoint 依赖可变缓存，以及恢复/记忆身份缺口，已在本次本地收口修正；准确代码版本以本次 Git 提交为准。
- 持久库 schema 5 保存源事件 ID、原文 SHA、字符跨度与值跨度；同值不同位置不能合并。entity/attribute/value/supersedes 只来自有来源的显式注解，旧证据保留并共同进入同一个 F，不由外部规则判定新旧真假。注解 token 参与共享 encoder 的上下文，复制候选只含原文 token。观察顺序、说话时间、生效时间独立；未知时间保持 None。
- 词法候选和少量非当前事件的最近候选共享总预算，当前问题自命中不再必然挡住历史候选；这只是候选供给，仍不等于主动跨库回忆或已学会指代。
- 训练默认 exact resume 比较源码、分词器、全部数据和优化/调度合同；旧无合同权重需显式一次 fresh_optimizer 接纳，之后继续恢复同一 Adam。warmup 和预算只按真实成功 update，skip 消耗独立 data cursor 与有界 attempt，不重复喂开头数据。
- 无明确语义依赖标注的训练行保守保留完整历史信用，明确标记 conservative_full_history；这不宣称每个事件都是必要依赖。真实 copy 来源标注的接口已打通，恢复的旧课程没有这种标签，不能把接口存在说成该目标已训练。
- 修复源码**尚未正式重训**。旧权重四条件 0/6 仍是失败基线；目标测试只证明相应执行契约，旧 GPU 显存/耗时不代表新的完整信用路径。代码和设计一致性不能推出学习成功必然发生。

## 3.0.3 源码审查后的边界与不变量（2026-10-26）

- A1 在事件课程和统一推理课程中均为下一 token 等于 EOS；同一个 stop 通道不能同时接收相对深度 CE 的充分性标签。首输出位置可以停止，空 utterance 是有效输出。深度收益由 anytime 目标考察，不把发声停止等同于终止主体。
- A12 的初始 state/history_mean 必须先投影到 state_radius，内容仍受独立 content_radius 约束。若初始历史和后续状态均在半径 R 内，β∈[0,1] 的 EMA 才能由凸性保证持续在半径内；范数有界不证明 F 收敛、更不证明认知正确。
- 文本事件在候选 ThoughtState 完成后一次提交；中途失败恢复事件前的状态、tokens、header/session、日志与读出。感官事件同样保护文本观察和感官 F。已完成的用户观察与后续持久化是两个明确边界：写库失败不会谎称从未观察，调用者必须处理失败；单次记忆写入的全部分块只发布一个可见版本，失败不暴露半个源事件。
- `learn_turn` 和 `learn_response` 共用目标构造，`TurnResult.loss` 为平均 dialogue CE；辅助目标携带 sum/count，权重和 optimizer 只归训练器。恢复校验绑定 latest/log/open event/token timeline，旧内容不能凭单改元数据替换已观察内容。
- 训练计算身份覆盖完整 brain3 源码与训练/验收工具；架构锁覆盖 brain3、tools、唯一训练入口和权威文档。正式统一课程执行路径验证真实硬件回执，源码封印本身不授予训练资格；development 不能写唯一活跃 checkpoint。
- 当前公开 `say_next` 已提供下述逐 token 发声/观察交错接口，`say_turn` 只聚合相同接口；`think_one` 可继续同一状态但需调用者驱动。模型自主行动、持续在线学习和跨候选主动回忆闭环仍未完成。这里保留最终目标，不把外部定时循环或条件路由宣布为已实现自主主体。
- `_timeline_ids` 和局部 K/V 随经历增长；尚无无限运行的资源上界、语义保持压缩和恢复协议证明。已有 row-boundary 课程恢复不等价于终身连续学习恢复。模型不因这些缺口被替换成另一套答案系统，缺口须在同一 F 的设计中继续解决。

## 3.0.4 同一状态的可中断发声（2026-10-26）

`Brain3Runtime.say_next()` 从已经存在的 `ThoughtState` 最多发出一个 token，或返回本段停止；不要求再次提交用户问题。`say_turn` 保留整段回答接口，但只调用相同的 `say_next`，不再保留第二段生成循环。`finish_speech()` 是调用者明确关闭当前片段，只清游标，不推进 F、不加入 EOS、不清思维。不存在由计时器、阈值组合或规则表决定“现在该思考还是该说话”的新控制层。

1. 新片段只消费一次真实 assistant cue；继续发声或中间调用 `think_one` 不重放 cue。显式切换会话时仍消费唯一 serializer 的会话标记。
2. `Brain3BlockLM.thought_readout` 是 token_step 和当前状态发声共用的完整读出，包括语言、同一 self_readout 和来源 copy mixture；读出不推进 F。每次 `say_next` 都读取当前状态，不能使用插话/思考/回忆前缓存的 logits 或旧 copy IDs。选中非 EOS token 后，只通过原 `_advance_tokens → token_step → cognitive_step` 提交一次。
3. runtime 只新增一个指向既有事件日志的 `_speech_event_id`，不复制 ThoughtState、不保存另一套生成缓存。连续发出的 token 扩展当前 assistant 片段；外部观察成功后关闭片段，随后发声记为时间上更晚的片段。插话前后的输出不得拼成一个假的连续事件，所有 assistant 来源仍为 endogenous，不自动写为外部事实。
4. 每个返回给调用者的 token 已经提交到状态、词法时间线和事件日志。后续失败只回滚当前未完成动作及其采样 RNG，不能撤销已经返回的输出。观察失败同样恢复先前发声游标。`say_turn` 在整段成功前不向调用者交付 token，因此仍保留原有整段回答事务，失败回到已完成的用户观察边界；它与 `say_next` 共用现有事务方法。API 串行调用，不宣称支持多个线程同时修改同一个 runtime。
5. `SpeechStep.token_id` 为规范 token 身份；`text` 是当前片段的完整累计 decode，保留空白。BPE token 不一定是完整字符，调用者按 event_id 更新累计文本，不能把每步 text 当增量拼接。`stopped` 只结束本段发声，不结束主体。
6. `ThoughtState.recalled_token_ids` 与同一 recalled bank 的 K/V、copy keys、evidence IDs 同时 attach/clear/carry/refresh/clone/save/restore。它是源证据 token 对齐，不是目标答案的 copy 标签，更不是按相同词猜来源。`activate_recall` 同时接通原先漏传的 copy keys，来源地址训练和推理共用。
7. runtime 快照 schema 4 保存已提交片段游标、trace 和 bank token 对齐；恢复先校验游标指向最新 assistant、trace 等于已提交正文 token，再整体替换现场。旧 schema 缺少上述信息，拒绝猜测迁移；这不更改模型 checkpoint 参数结构。贪心续跑可按 token 边界恢复；温度采样额外依赖调用者保存并恢复同一 CPU generator 状态，runtime 快照不声称单独覆盖这部分外部 RNG。

8. 每个新生成 token 的 speech trace 继续来自同一次 `thought_readout`，并额外保存该 token 的词表概率、copy 概率、最终混合概率、copy gate，以及所有匹配 evidence token 的 attention、Memory evidence identity 和位置。这里的 copy 概率是同一 attention 在词表 token 上聚合后的质量，不是重新计算的第二个分布；因此可以区分“F 的词表读出”与“F 召回证据后的复制读出”。已有快照只有 `token + stop` 时，恢复会把新增字段置为显式未知并保留历史 token，不从当前 Memory 猜来源；下一次新发声才产生完整归因。该记录只解释同一 F 的读出，不改变采样、状态推进、事件写入或优化器。

典型交错只使用同一对象：

```python
runtime.observe_event("user", "先谈谈这个问题。", session_id="live", remember_fact=True)
first = runtime.say_next()       # token 已提交，或模型停止本段
runtime.think_one()              # 同一状态继续 F，不重复上一句话
second = runtime.say_next()      # 读取思考后的当前状态
runtime.observe_event("user", "补充一条新信息。", session_id="live", remember_fact=True)
third = runtime.say_next()       # 新信息之后的发声片段，同一主体状态
runtime.finish_speech()          # 调用者暂停输出，思维仍保留
```

这一步只闭合交错执行能力。何时主动思考、发声、寻找新证据，以及经历反馈怎样更新参数，仍需同一 F 的可学习合同与训练证据；本接口不替模型作这些决定。全历史 token/KV 和逐步事务的资源开销仍存在，没有通过静默裁剪假装完成无限运行。

### 3.1 Language Step

本节与 §3.2 解释 Foundation 的两个计算视图；实体时间线的真实执行、停止与恢复以 §3.0.1–§3.0.4 为准。

完整 causal block 经过 encoder + pre1/pre2，然后所有位置直接走同一个 `lm_head` 做 dense next-token CE。

目的：学习词法、语法、世界统计和基础表示。

普通 Foundation 正式比例为 4 个 Language Step : 1 个 Reasoning Step；internal-F structural recovery 为避免新增块只在 recurrent path 上长期饿死，临时使用 **1:1**，恢复完成后不把该比例扩散到普通 Foundation。

### 3.2 Reasoning Step

对 block 中稀疏 causal anchors：

- 构建当前上下文 K/V；
- 初始化 `ThoughtState`；
- 重复调用同一个 F；
- 每一拍更新 state/query/history；
- 同一个 `lm_head` 对不同深度状态做 next-token 监督。

Foundation 的 recurrent update 另外加入一条**因果拒绝采样 / 自选择信用**，但不新增模型：

- 同一个 F 先按既有 1/2/3/4/6/8 拍时间展开产生候选 readout；候选生成阶段看不到真实 target；
- 每个正式 reasoning step 的 32 个监督位置组织成 **8 个 × 4-token 连续局部窗口**，窗口分布在整个 4096-token block；每个位置仍只使用自己的因果前缀；
- forward 完成后才用这些位置的真实 next-token CE 作为 detached judge；4-token 均值用于降低单 token 偶然命中的噪声；
- 在本次实际展开已经产生的配置深度中，若最佳 recurrent depth 相比 0拍平均 CE 至少改善 **0.05**，该窗口才被接受；
- 被接受深度的正常 CE 以 **0.20** 权重额外 replay 回同一个 F；未接受窗口没有额外 replay，但仍保留原本的 multi-depth CE；
- judge 只负责训练后的信用分配，不参与运行时或训练时的实际拍数选择，因此不是隐蔽的 target-conditioned stop policy；
- 这不是人工 CoT SFT，也不是第二个 reward model。它强化的是模型自己已经产生、并被真实 continuation 证明有效的内部时间深度。

#### 3.2.1 人话版：这次到底改了什么

可以把一次 reasoning 想成下面这个过程：

1. 模型只看到当前位置之前的内容。
2. 它用同一个 F 自己继续想 1 拍、2 拍、3 拍……最多到本次预算允许的深度。
3. 每一拍都会形成一个“如果现在回答，我会怎么预测”的结果。这里不是并行分叉出很多套不同思路，而是**同一条连续思考轨迹在不同时间深度上的多个快照**。
4. **这些思考全部结束之后**，训练器才拿真实后文出来检查：哪一拍真的让预测变好了？
5. 如果某个深度比 0 拍明显更好，就额外强化这条已经发生过的思考轨迹；如果没变好，就不给这份额外奖励。

最重要的区别是：

`真实答案不负责指导它怎么想，只负责事后判断它刚才想得有没有用。`

例如当前位置后面的真实内容是“苹果会落到地面”。模型在思考时并不知道这几个未来 token：

- 0拍预测得很差；
- 1拍稍微好一点；
- 2拍最好；
- 4拍又开始跑偏。

那么训练器会在所有预测已经产生以后看到真实后文，发现“2拍确实比0拍好”，于是给2拍对应的同一个 F 额外一点梯度信用。它**不会**因为已经知道答案而提前命令模型“这题想2拍”，也不会把“苹果会落到地面”塞进 ThoughtState 再让模型假装推理。

因此这次改动学习的是：

- 哪些内部状态变化真的提高了未来预测；
- 哪些拍数经常只是空转或越想越差；
- 同一个 F 的哪类时间展开值得继续加强。

它暂时**还没有**学会真正的运行时 stop/continue 决策。当前训练时实际思考几拍，仍由最低深度配额 + 模型自身预测熵决定；真实答案只在思考结束后用于训练信用。这一点必须和后续 `reasoning_posttraining` 区分开。

也可以用一句更短的话概括：

> **以前是“每一拍都教它正确答案”；现在是在这个基础上，再让它自己产生多种思考结果，然后用真实结果把真正有帮助的那种思考额外强化。**

再换一个更接近“学生做题”的比喻：学生先不看答案，连续做下去；老师分别在“想了一会”“又想了一会”“继续想了一会”这些时刻拍照。最后老师才拿标准答案检查：哪个时刻的思考状态最接近正确，就把那个阶段产生的有效变化多强化一点。它不是让学生同时写六套互不相干的解法。老师仍然知道答案，但答案没有在学生思考之前塞给学生。

递归拍数是计算深度轴，不是新增网络层。理论上同一 F 可以继续递归，因此“更深思考”主要通过时间展开获得，而不是不断加深参数层数。

但更多拍数不保证更好；深拍可能产生 overthinking / state drift。因此后续 Reasoning Post-training 必须学习计算预算和停止策略，而不是固定认为越深越好。

#### 3.2.2 2026-10-14 recurrent / memory 结构反事实审计

在正式 `brain3.pt` step **332218** 上做了只读 held-out 影子消融；没有 optimizer step、没有覆盖权重、没有改变当前 Foundation 课程。结论用于防止后续重复尝试已经被证伪的结构改动：

- **不能简单删除 `after = liquid_state + mem` 的直接 memory residual。** 当前权重下，1拍 held-out PPL 从约 **37.37** 退回 **58.95**（0拍约 **58.39**）；旧版隔离实验也已验证仅把 memory 留在 Liquid drive 内无法承担快速工作记忆写入。因此 `+mem` 不是可随手删除的补丁。旧版“写后强制 RMS 归一化”同样没有超过 baseline，也不作为正式方案。
- **不能把 Foundation local query 生硬改成 `Q(state + content)`。** 该影子改动确实让8拍相邻检索 argmax 变化率从约 **26.4%** 降到 **22.1%**，但8拍 PPL 反而从约 **50.28** 变为 **52.03**。因此“检索轨迹更稳定”不等于“语义更正确”；当前 recurrent state 需要能够改变后续检索目标。
- 正确 K/V 绑定具有明确因果价值。同一 held-out 上，`full` 的 1/2/8拍 PPL 约 **37.37 / 36.78 / 50.28**；`memory-off` 约 **58.95 / 60.17 / 80.98**；打乱 value 绑定约 **59.10 / 59.06 / 86.34**。因此第二拍以后较低的 attention peak 不能直接解释为“memory 已经失效”；soft retrieval 仍在提供真实信息，错误绑定反而会在深拍中累积伤害。
- 当前多深度训练已显著改善旧版共享参数梯度冲突。recurrent-only held-out 梯度中，1拍 vs 2拍总 cosine ≈ **0.898**，1拍 vs 4拍 ≈ **0.705**，1拍 vs 8拍 ≈ **0.494**，4拍 vs 8拍 ≈ **0.885**；旧 checkpoint 的 1拍 vs 8拍平均曾约 **0.15**。因此当前主要问题不是“深拍彼此完全打架”。
- 剩余最弱的梯度一致性集中在 local-memory 地址：1拍 vs 8拍 `memory_key` cosine ≈ **0.198**，低于 `liquid` ≈ **0.677**；而4拍 vs8拍 `memory_key` ≈ **0.913**。这与当前 local bank 的双重角色一致：浅拍依赖精确 token-transition 地址，深拍依赖同一 key 空间做 recurrent navigation。
- Foundation local key 仍是 `K_s = key(token_embedding[s])`，所以相同 token 在不同语境中的 key **数学上完全相同**；扩大宽度或只增强 Query 不能消除这种 exact collision。该限制已知，但本轮不在 Foundation 中途硬切 contextual local K：未适配的 causal-context key 影子混合即使只加入 5% 也降低当前 held-out，且当前 key 投影尚未被训练成上下文化地址空间。

因此当前正式决策保持不变：Foundation 继续使用快速 local token-transition bank，把 **causal contextual K 的正式学习放在 Memory Pretraining**。届时用同一个 F 训练 contextual recalled/long-term bank，并以 `normal > memory-off / shuffled` 和严格因果边界验收；不为解决 local collision 新增第二认知网络、专家或并行模型。

## 4. ThoughtState 与连续思维

唯一运行时 `brain3.continuous.Brain3Runtime` 持有一个 `ThoughtState`：

- `state`：当前认知状态；
- `content`：当前输入内容表示；
- `query`：当前检索/目标查询；
- `history_mean`：连续思维历史摘要；
- `keys / values`：当前观察的 causal working-memory bank；
- `ticks_done`；
- `last_progress`；
- 后续阶段可附加 bounded recalled memory，但仍进入同一个 F。

新的文字、RGB、PCM 观察都刷新/注入这一个 ThoughtState；没有第二个聊天模型、视觉专家或音频专家。

2026-10-26 本地收口后的实体契约：`observe_tokens` 是新文本的共同入口，首事件也逐 token 运行 F；仅以首个已观察 token 初始化，不能先把整段未来输入放进 state。因果 encoder 可一次编码整段，但第 t 次转移只读取截至 t 的 content 与相邻 token K/V。银行按切片共享存储，已有感官 K/V 保留。连续观察、教师回答、已发生的助手消息和自由生成都使用这条路径。

助手 cue 的每个 token 与真实 body token 各进入 F 一次。EOS 是预测的停止目标，不作为 body 输入；达到输出长度上限时最后说出的 token 仍必须完成唯一一次 F。完整提交包括 state、history_mean、query、content、K/V、ticks、progress；反向 checkpoint 重算只返回显式转移值，不改写 live ThoughtState 或读出缓存。观察路径不做无监督的大词表投影，但执行的 F 不变。完整 timeline 与 local K/V 随实际观察增长，不能把它们当作恒定内存成本；长期运行的资源上界尚未由这次短目标验证证明。

运行时快照 schema 4 在替换 live state 前校验全部张量、时钟、事件日志、分词器、实际模型参数与 buffer 身份、记忆库 UUID/精确版本/分区。拒绝恢复不允许半替换状态。`reset_thought` 是明确的新生命边界；新流有独立持久身份，写入顺序来自 store 的 `latest_observed_at`，不能由重置后的事件计数倒退。解绑记忆和库版本更新清除旧 recalled bank。

## 5. 当前上下文记忆

Foundation reasoning 内部的 `DynamicContextMemory` 是**当前上下文的瞬时因果 K/V**，不是长期记忆。

当前语义：

- key：由 token/context representation 经共享 key 映射形成；
- value：保持 next-token identity 语义；
- bank 一次构建，多拍只重算 query；
- 只允许 s<t 的因果读取。

历史上纯 token-identity addressing 存在同 token 在不同上下文发生 key collision 的局限。Memory Pretraining 的设计通过当前 F 对历史 Evidence 做 causal contextual re-encoding 来解决这一点，而不是新增专家网络。

## 6. 多模态

多模态是 Brain3 的 sensory input，不是第二个项目。

`brain3.sensory.Brain3SensoryEncoder` 支持：

- RGB image；
- PCM/audio。

sensory frontend 将输入编码并注入同一个 `ThoughtState/F/lm_head`。现有 sensory 训练证据主要来自 synthetic / controlled tasks，只证明接口和受控能力，不等价于自然世界视觉/听觉理解已经训练完成。

感官注入只改变观察 content 与 sensory K/V，不直接叠加 state/history 或抢写 query；随后同一个 F 提交一次真实感官观察。感官辅助训练和 runtime 共用文本观察与感官提交，depth 0 已包含感官观察那一拍，`ticks` 表示其后的额外思考。旧 sensory 路径的权重输出不宣称在此修复后逐值保持。

原独立 Fusion 薄桥已经退出主线；多模态只保留 Brain3 内部这一套定义。

### 6.1 局部神经元计算机快通路

`brain3.neuron_computer.NeuronComputerBank` 是同一个 F 内的出生静默快通路，不是第二模型、第二 runtime 或第二 checkpoint。每个 cell 有独立的 4 维内部状态（`neuron_bank_state_dim`）、输入预测器和结果预测器，只用自己的预测误差做局部更新；没有共享任务 loss，也没有反传穿过这个 bank。

- 输出门 `gate` 出生为 0；门为 0 时该分支被直接跳过，`cognitive_step` 与无 bank 时逐值相同（有测试覆盖）；
- bank 的权重/状态是 buffer，不是 Parameter：参数总数和 Adam 身份不变；
- 旧 checkpoint 不含 bank 键时，`load_state_dict` 注入出生值，并强制 gate=0、learning=False、本地状态清零；即使调用前打开过 gate，也不能污染继承 checkpoint；
- 学习开关 `learning` 出生关闭；只有显式打开、处于训练模式且 `B=1`、`A=1` 时，bank 才从同一条 F 经历中更新；B>1 或并行 anchor（A>1）且 gate/learning 打开会显式报错，不做静默跳过；
- bank 几何暂时固定为 `cells=32, state_dim=4, input_multiplier=4`；配置暴露了这三个字段，但当前 checkpoint 重建路径仍可能从旧 config 建模型，因此自定义几何在构造时 fail-closed，避免保存/重载形状不一致；
- 局部更新对输入/目标做尺度归一化，并对 delta 与权重做上限约束；长闭环测试覆盖 300 步 gate=1.0 有界；
- bank 的 `H_prev` 不是 `ThoughtState` 时间线的一部分：只在局部学习时推进，`carry_state=None` 的新 thought 会清空它；正式训练入口尚未接入 bank，当前不宣称已具备快通路能力；
- probe `tools/neuron_computer_probe.py` 只读加载 active checkpoint，门保持 0，只观察局部预测误差趋势；它写一个 observation JSON，但不保存 checkpoint、不写 Memory。误差不要求单调下降。

这个通路补的是“局部状态、局部预测、局部可塑”的神经元计算机层，不宣称已经带来语言/多模态能力；能力结论仍须由冻结 held-out 和独立保留测试给出。

## 7. 训练与测量契约

所有正式训练从 `train_current.ps1` 调度，使用同一 F、共享读出和唯一 checkpoint。Foundation 专属机制不自动成为统一训练默认；当前统一训练以 §3.0.1–§3.0.4 和 `docs/UNIFIED_TRAINING_PLAN.md` 为准。历史课程比例、深度配额、LR 数值与性能读数见 [历史设计记录](history/2026-10-26/DESIGN_RECORDS.md)。

训练语料允许重放，评估隔离不随重放放宽。课程记录来源、分区与字节身份；使用领域课程时显式声明行归属，不能按行号取模猜域。仍被活跃课程依赖的语料不能先归档或删除；课程退役须检查当前身份、安全暂停和冻结 confirmation。

### 7.0 Foundation 能力门槛

毕业需结合跨域留出趋势与证据给足的受控能力。总 PPL、训练 loss 或课程完成均不能单独批准毕业；训练与评估来源必须隔离。

### 7.0.1 冻结留出集与词表相容性

冻结原文、块和身份。词表扩展后须证明旧 ID 含义未变、冻结块解码相同；不满足时不得沿用旧量尺。模型词表与冻结块词表是不同的身份：模型使用 `tools/tokenizer_128k.json`，Chinese-Clean 原块使用 `eval/chinese_clean/block_tokenizer.json`；读取时仍核对原 manifest 的哈希。

### 7.0.2 通路归因

归因只覆盖实际测量的执行通路。0 拍语言结果不能替代递归 F 的能力判断；旧实验结论仅对当时状态成立。

### 7.0.3 课程边界测量

课程交接显式登记测量命令，结果追加留档。测量在独立只读入口执行；登记凭据本身不代表完成测量。

### 7.0.4 深度诊断

深度仪器当前用于诊断，不接管运行时。训练可用真实标签，推理不得读取未来答案；是否采用学习到的策略另需证据。统一课程发声 stop 的 EOS 标签遵守 A1。

### 7.0.5 泛化证据

训练分布改善不能替代独立泛化证据。课程交接继承权重、Adam、global step 与 seen tokens，并建立新课程的数据身份和验证基线。

### 7.0.6 文本信息通路

上下文扩维保留出生函数，并保证新坐标获得梯度；identity path 复用同一 embedding。迁移保持数据位置和成熟状态，通过可恢复事务发布。

### 7.0.7 受控能力

Foundation 受控题面提供所需证据，候选满足等 token 长度与边界检查，采用确定性计分，并控制选项顺序。该测量不替代自由交流能力评估；当前实体 holdout 的规则判分与语义复核边界见 A16。

### 7.0.8 对比绑定

训练控制频率捷径与答案位置；供给记录重复情况。泛化分别测同生成器留出与不同操作结构留出。旧有限题库出现背题，只支持该实验的失败结论，不能推出任何有限数据都只能被记忆；扩充供给也不自动证明学会了规律。

### 7.1 学习率

Foundation 控制器绑定目标、验证集及域权重身份，以留出改善和有效训练时间判定试探。有害试探完整回滚 model / Adam / RNG / cursor；收益未证实但无害时仅恢复稳定 LR，保留所得权重。验证不参与梯度。

交接基础 LR 读取 `selected_lr × current_factor`，不能继承最后一批已乘域倍率的 LR。目标、验证或域权重变化须重建对应证据基线。计划可显式声明按课程 cursor 执行的 `lr_finish`；它乘在控制器 LR 上，不恢复旧全局机械降温。统一课程 warmup、预算与优化器合同以现行训练计划及训练器为准。

### 7.2 词表迁移

唯一迁移实现为 `brain3/vocabulary.py`。追加式 BPE 保留旧 ID、合并顺序、旧词表行及 Adam 状态；新增矩清零，输出负偏置只是待校准初始化。旧行继承不保证新分词或扩展 softmax 后函数不变。

存储位宽必须容纳全部 ID。课程从原文重编码，保持来源隔离，绑定 tokenizer、语料及回执身份，重建验证与 LR 基线；不得跨分词方式直接拼接 raw PPL。安全暂停后迁移唯一 checkpoint，继承训练历史，不自动晋升学习阶段。

### 7.3 执行优化与测量边界

仍使用同一 `DMLFriendlyAdamW`。CUDA 融合执行、深度读出合并投影和设备资源下的 dense CE 分块只改变执行调度；成熟矩、坐标年龄、目标位置和信用语义必须保持。CUDA step 张量是可重建缓存，不作为持久状态。

有限 loss、真实全梯度 RMS 与裁剪在 Adam 前完成；纯 telemetry 不得擅自改变数学或数据顺序。吞吐比较须控制模型、数据、精度、设备状态与预算；跨进程重启的单点差异不能单独当成优化收益。旧算子或旧短跨度 GPU 读数不授予当前完整历史课程的硬件资格。

## 8. Checkpoint 规则

`checkpoints/` 中只能有一个 `.pt`：`brain3.pt`。

checkpoint 是训练状态，不是源码版本系统。它必须包含：

- model parameters；
- optimizer state；
- global step / seen tokens；
- RNG；
- tokenizer identity；
- learning stage；
- current course progress；
- sensory state（若存在）；
- structural history / confirmation evidence 等必要被动元数据。

训练过程中直接原子更新这一份文件；不再 Prepare→working→Publish→latest。保存根据宿主和容器实际可用内存选择 RAM 或有界文件暂存，最终文件先 fsync 再原子替换。结构交接通过可恢复事务发布，不能因重入再次扩容。Foundation 之后的阶段须绑定唯一持久库身份；课程行边界恢复与 runtime 连续状态恢复的区别见 A15。

## 9. 结构增长

结构增长的唯一目的，是给同一个 F 增加有证据支持的认知容量；知识量增长本身不自动触发 widening。增长不等于扩大外部状态宽度：如果 4096D ThoughtState 已足够承载状态，优先在 F 内增加非线性变换容量，避免同时膨胀 embedding / lm_head。

`brain3.structural_growth` 的统一规则：

- 只读唯一 `brain3.pt`，在内存中构造 widened F；
- inherited coordinates 精确复制，新坐标由 output/growth gate 保证出生函数保持；
- inherited Adam moments 同步迁移，新坐标 optimizer moment 和独立年龄从 0 开始；
- 对 language、reasoning、final 做确定性 preservation check，并确认新坐标真实获得梯度；
- 通过后用 checkpoint writer 原子替换同一 `brain3.pt`，不创建 parent/child 并列模型；
- 安全暂停、课程身份、数据位置、RNG 和恢复事务必须完整保留；重入只完成已有事务，不能重复扩容。

当前 checkpoint 已经从 1024D 函数保持 widening 到 4096D，并含两块共享的 `4096→16384→4096` internal-F residual block。ThoughtState、query、memory interface 和 lm_head 输入宽度仍为 4096；当前恢复配置的 `mismatch_full_weight`、`address_repair_gate` 和 `cognitive_growth_gate` 均为 1.0。它们属于同一个 F，不按任务或语言路由，不形成 MoE。

内部 F 的出生函数、成熟 Adam、坐标年龄和全容量交接已经有明确事务语义；历史课程中的 gate 比例、GPU-hour 和恢复曲线只用于溯源，见 [历史设计记录](history/2026-10-26/DESIGN_RECORDS.md)。未来再次增长必须证明瓶颈确实在 F 容量，并重新通过函数保持、梯度和独立能力证据；不能因为记忆库或数据变大自动扩容。

## 10. 长期记忆设计

长期记忆不是第二个神经网络，而是**唯一 F 外部的因果 Evidence / Knowledge 状态**。

核心原则：

1. durable truth 保存 source text/tokens/provenance/time/revision；
2. latent vector 是当前 F 可重建的 cache，不是永久真相；
3. ingest ≠ observed ≠ readable；
4. 任何 prediction 只能读在该因果边界之前已经 observed/committed 的 Evidence；
5. persistent store 只有一个 monotonically advancing latest state；
6. 最多允许一个不可被正式 runtime 读取的 staging transaction，用于训练/探测；成功后原子 commit，失败直接丢弃；
7. 不允许 memory branch / alternate future。

### 10.1 Memory Pretraining

Foundation 完成后才允许进入 Memory Pretraining。

目标不是先训练 autonomous memory policy，而是让同一个 F 学会：

- 从过去 Evidence 中得到有用信息；
- contextual key 解决相同 token 在不同上下文的碰撞；
- bounded recall；
- 在相同预测位置上，normal memory 必须优于 memory-off 和 shuffled-memory；
- 不发生未来信息泄漏。

该阶段允许 teacher-forced commit、persistent read、memory ranking；不允许 autonomous read/write。

**生产交接基础设施（2026-10-18）已经接通，但这不等于 Foundation 已毕业。** `train_current.ps1 -Action PromoteMemory` 是唯一正式 Foundation→Memory 晋升入口；它只能在当前 Foundation 课程已经到终态后执行，并要求一份与**同一个 checkpoint step / seen_tokens** 绑定的显式 PASS 收据、owner approval、受控能力证据与独立 held-out language 证据。晋升不创建新模型，只原子改写同一 `brain3.pt` 的 stage metadata，并绑定一个 `latest_version=0`、无 open transaction 的唯一 persistent-memory store；model / optimizer / RNG / global step / seen_tokens / 数据位置均原样继承。项目仍然不定义一个凭 PPL 或任意单一准确率自动毕业的阈值。

Memory 语料入口为 `brain3/memory_corpus.py`（CLI：`tools/memory_corpus.py`）：source preflight → 文档级去重 → **按文档稳定哈希永久切 train / development / confirmation** → 以当前 tokenizer 生成带 provenance / document span / tokenizer SHA 的 `EvidenceRecord` → verifier 检查 split 文件 SHA、tokenizer identity、Evidence identity、token 范围、文档跨 split 泄漏。Foundation 阶段只允许把 **train** Evidence 预先 `INGEST` 到 version-0 store；这一步不产生 `OBSERVED`，因此不会让任何内容变成 `READABLE`，development / confirmation 也不会通过默认生产 ingest 路径进入 store。

验收入口为 `tools/evaluate_memory_pretraining.py`。同一个 F、同一个预测位置分别测 `memory-off / normal / shuffled-memory`；shuffled 只破坏 key→value 对应，不换 key 的 provenance。每个 probe 的 `observed_at` 就是因果边界，所有更晚 Evidence 都是真正的 future，用于直接统计 `future_leaks`；同时记录 contextual-key 与 token-identity key 的余弦分离度。Foundation 尚未正式晋升时只允许 `--shadow-prestage` 做**不落 checkpoint、不得作为正式 Memory 阶段证据**的只读诊断。

## 11. 后续学习阶段

阶段必须单向推进，checkpoint 中的 `learning_stage` 是唯一当前阶段。能力代码即使已存在，只要当前 stage 未开放，就不能被 runtime 激活。

顺序固定：

1. `foundation_pretraining`：基础语言、浅 reasoning；
2. `memory_pretraining`：因果长期记忆读取；
2.5 `dialogue_posttraining`（2026-10-20 owner 批准新增）：对话行为训练（SFT → 拒绝采样/DPO），位于记忆之后、推理之前；能力位 `dialogue_behavior_training` 仅此阶段起为真；
3. `reasoning_posttraining`：动态深度、停止与 overthinking 控制；
4. `experience_posttraining`：read/skip、write/skip、revision、延迟信用；
5. `structural_posttraining`：知识节点/关系 split、merge、rewire；
6. `autonomous_learning`：自主选择学习、复习、修订与计算预算。

阶段交接必须相邻并满足证据合同，不能跳升；Foundation 之后的 checkpoint 绑定唯一持久库 UUID 与对应单调版本。阶段元数据本身不证明能力完成。

后续训练必须继续复用同一个 F 和同一 checkpoint，不创建“记忆模型”“推理模型”“自主模型”等并列模型。

## 12. 自主学习目标

最终目标是 Foundation 后逐渐把知识获取和维护从“全部写入权重”转为：

- F 学会从 Evidence/Knowledge 状态中学习和推理；
- 自主判断什么值得观察、记忆、复习、修订；
- 根据真实未来效用分配计算和记忆预算；
- 延迟结果给 read/write/revision/structure actions 信用；
- 必要时结构化知识，而不是无限扩大核心 F。

自主学习必须服从因果性、资源预算和唯一状态原则。

### 12.0 语言基础怎样在同一个连续体内形成

小梦的语言基础不能用几条孤立的“问题 → 标准答案”课代替。人类早期语言形成的可用外部证据指向一个连续过程：同一个对象或动作在共同情境中反复出现，照料者的回应紧跟婴儿当前的注意和发声，声音在跨情境的统计共现中逐渐绑定到意义，成人再用保留核心意义的重复、扩展和重述把片段拉成长句。词义、轮流和组合不是三个互不相干的模块，而是在同一条经历时间线上一起变稳。共同注意、轮流互动、跨情境词义统计和成人扩展的研究支持这些机制，但它们不能直接证明 Brain3 已经学会语言；对 Brain3 的结论必须来自参数更新、重载复现、延迟保持和未见情境迁移。

因此，语言基础实验只使用当前唯一的 `Brain3Runtime`、`ThoughtState`、`PersistentMemoryStore` 和 `OnlineDialogueTrainer`，不增加语言专家、答案路由器、模板解码器或第二套训练入口。每个学习片段保持真实事件顺序：

1. **共同情境代理**：教师在一段连续文本情境中明确同一个对象、动作或结果，随后改变表面说法但保留事件关系。文本情境只能作为共同注意的受控代理，不能写成已经具备视觉共同注意。
2. **轮流互动**：教师先给出一个短提示，模型在同一个状态上发声或做出片段反应，教师立即针对这个反应回应、确认、澄清或扩展。回应内容必须由当前事件决定，不能靠关键词表把问题跳转到预设答案。
3. **词和短语**：一次只引入少量新形式，让它在不同对象、动作和结果中重复出现；同一句话不连续灌输多遍。目标是让 F 在时间线和 Memory 中积累跨事件关系，而不是让输出头记住一条字符串。
4. **模仿与扩展**：模型给出片段时，教师先保留它的核心意义，再用自然的完整表达重述，例如模型说“球”，教师回应“这是一个球”；监督目标是这次真实回应，之后在新情境中观察模型是否自己使用“这是一个……”。扩展不是外部答案选择器，也不保证自然发展中一定产生同样大小的效果。
5. **组合**：只有熟悉形式在多个情境中稳定后，才把两个或三个已出现的词放进新的关系中，例如“球在桌上”“我拿球”。组合课的目标必须包含未见过的实体或顺序，不能把训练句原样复读当成语法形成。
6. **间隔和迁移**：同一意义在相隔的经历中再次出现，并更换对象、说法和事件结果。下一课先让模型自由反应，再给明确纠正；参数 digest、唯一 checkpoint、Memory UUID/version 和重新加载后的行为一起记录，不能只看本课 loss。

这些阶段不是外部调度器替主体决定“该说什么”，只是教师如何安排真实经历的研究设计。每一个事件仍通过 `observe_event`/`observe_assistant`/`say_next` 推进同一个 F；每一个明确纠正仍通过 `learn_response` 沿 question → attempt → feedback → target 的连续图回传一次；唯一 `update_from_result` 执行 backward、clip、Adam 和原子 checkpoint 提交。普通对话保持同一数值状态，参数更新只在教师明确给出 target 时发生。

本路线的最小可证伪对照为：共同情境顺序与打乱顺序、及时且相关的回应与延迟/无关回应、跨情境重复与完全相同句子重复、扩展重述与直接给答案、熟悉词的新组合与训练句复现。每一组都必须保持输入量和一次更新边界可比，并在更新后重新加载唯一 checkpoint 做延迟测试。若只在原句上变好、在新情境或延迟测试中不变好，就只能记录为局部记忆或输出偏置，不能称为语言形成。

当前 Brain3 还没有视觉或听觉的自然共同注意输入，也没有学会自主决定何时观察、何时发声、何时继续思考。文本连续情境、教师轮流和现有 Memory 只能验证这条研究路线的部分因果链；它们不等于婴儿的完整发展环境，更不等于 通用智能 证据。

#### 12.0.1 连续语言经历的实际数据流

一课不是一个“答案样本”，而是同一个 F 在时间上经历的一小段生活。实现上不增加新的认知模块，事件只沿现有生产者到消费者链移动：

```text
教师输入
  → Brain3Runtime.observe_event
  → 同一 ThoughtState / 同一 F 的 _advance_tokens、recall_for、say_next
  → 模型尝试写入 observation_log 与 timeline
  → 教师针对当前尝试给反馈
  → OnlineDialogueTrainer 先写 pending marker
  → observe_event(反馈, remember_fact=True)
  → `remember_fact=True` 已在反馈事件边界提交唯一 Memory version
  → learn_response(target)
  → `update_from_result` 执行一次 backward → clip → Adam → checkpoint SHA-256 CAS 原子替换
  → append row → runtime snapshot → manifest（最后才清除 pending）
  → reload 后的同一 F 接受延迟/新组合 probe
```

每个学习片段至少保留以下身份字段，不能把事件聚合成最后一句话：`experience_id`、四个 event id（question、attempt、feedback、target）、`session_id`、`observed_time`、`valid_at`（未知就保持未知）、事件来源、原文、前后顺序、实际进入 F 的 tokenizer ID 数量、参数更新前后摘要、checkpoint SHA-256、Memory UUID/version、snapshot/manifest/row hash。`attention/context.bound` 若当前实现没有独立的共同注意选择字段，只记录现有 recall 候选、recalled evidence 和 ThoughtState 摘要；不能凭空声称已经有视觉共同注意。

事件身份和数值状态的关系必须保持单向因果：先让 F 看到当前事件并产生反应，之后教师的反馈才可作为后继事件进入 F；反馈的 Memory 写入发生在事件已经被观察之后；target 的 loss 只能沿本课真实 graph 回到 question、attempt、feedback 和 target 的共同边界。当前实现的提交顺序是 Memory 先于 checkpoint：反馈事件成功观察后先推进唯一 Memory version，再进行一次参数更新和 checkpoint CAS，最后写 row、snapshot、manifest 并清除 pending。若 Memory 已推进而 checkpoint 更新、row、snapshot 或 manifest 失败，不能猜测回滚或继续复用已改变的内存模型；保留 pending，trainer 进入 poisoned 状态，下一次必须从 canonical checkpoint 和同一 Memory 身份重新核对。禁止预先把 target 写进 Memory、把答案先塞进 context bank，或由外部关键词判断该输出应该是什么。

实验回执的输入合同固定为：UTF-8 原文、当前 tokenizer 序列化内容的 SHA-256、模型 checkpoint SHA-256、固定 seed、`LearningStage`、device、`ticks`、`max_new_tokens`、每类事件 token 上限、总 F token/credit span 上限、更新次数和临时实验根目录。事件 `role` 只能是 `user/tool/system/assistant` 中代码实际允许的值，教学四事件固定为 question → endogenous attempt → teacher_feedback → teacher target；`event_id` 在一个 session 内唯一，重复身份拒绝；`teacher_target` 只能紧跟已经完成的同 session 普通回合，不能跨 session 或在没有 attempt 时猜测纠正。提前 EOS、空 attempt、长度截断和预算超限都按现有 runtime/receipt 字段记录，不能用空字符串掩盖事件缺失。immediate、delayed、unseen probe 必须在回执里单独标明 split、seed 和原始文本，不能把 probe 结果回写训练 row 或用来挑 checkpoint。

为避免后续对话只记住概念而忘掉边界，本实验的回执字段按以下最小类型合同解释：

| 区段 | 必填字段和约束 |
|---|---|
| `experiment` | `schema` 固定字符串；`seed` 为非负整数；`checkpoint_sha256`、`tokenizer_sha256` 为 64 位十六进制；`learning_stage`、`device`、`ticks`、`max_new_tokens`、`f_token_budget`、`update_budget`、`split` 均显式记录；`update_budget` 每课只能为 1；`split` 只能是 `train_lesson`、`immediate_probe`、`delayed_probe`、`unseen_probe` 或明确的消融名。 |
| `event` | `event_id`、`session_id`、`role`、`source`、`content`、序号和时间字段原样保存；`valid_at` 为 null 或非负整数；同一 lesson 的四个身份不可重复；原文使用 UTF-8，不能用替换字符或字符长度代替 tokenizer ID 账本。 |
| `lesson` | `question`、模型 `attempt`、教师 `feedback`、`target` 四段按原序出现；`attempt` 可为空但必须同时记录 `ended_by_eos`；没有明确 `target` 就没有参数更新；`teacher_target` 不得跨 session、不得跳过 endogenous attempt。 |
| `update` | `global_step_before/after`、实际 F token 数、loss/梯度有限性、opened-coordinate digest 前后值、Adam 恢复摘要、checkpoint SHA 前后值、Memory UUID/version 前后值；`global_step_after = before + 1` 才能称为一课更新。 |
| `persistence` | pending、row count/last id/row hash、snapshot hash、manifest hash、canonical checkpoint path 和 Memory path 全部绑定同一经验；任何一个身份缺失都不是可恢复提交。 |

最小 lesson 回执必须能还原下面的结构；字段名、枚举和空值语义固定，不能由测试临时发挥：

```json
{
  "experiment": {
    "schema": "brain3-language-formation/v1",
    "seed": 20261027,
    "checkpoint_sha256": "<64 lowercase hex>",
    "tokenizer_sha256": "<64 lowercase hex>",
    "learning_stage": "dialogue_posttraining",
    "device": "cpu",
    "ticks": 2,
    "max_new_tokens": 4,
    "f_token_budget": 256,
    "update_budget": 1,
    "condition": "full_chain",
    "split": "train_lesson"
  },
  "events": [
    {"event_id": "...", "session_id": "...", "role": "user", "source": "question", "content": "...", "observed_time": "...", "valid_at": null, "sequence": 0},
    {"event_id": "...", "session_id": "...", "role": "assistant", "source": "endogenous", "content": "...", "observed_time": "...", "valid_at": null, "sequence": 1},
    {"event_id": "...", "session_id": "...", "role": "user", "source": "teacher_feedback", "content": "...", "observed_time": "...", "valid_at": null, "sequence": 2},
    {"event_id": "...", "session_id": "...", "role": "assistant", "source": "teacher", "content": "...", "observed_time": "...", "valid_at": null, "sequence": 3}
  ],
  "update": {"global_step_before": 0, "global_step_after": 1, "f_tokens": 128, "parameter_digest_before": "...", "parameter_digest_after": "...", "checkpoint_sha256_after": "...", "memory_version_before": 0, "memory_version_after": 1},
  "persistence": {"memory_store_uuid": "...", "row_sha256": "...", "snapshot_sha256": "...", "manifest_sha256": "...", "pending_cleared": true}
}
```

这里的 `<64 lowercase hex>` 只是格式占位，不是可以填假的摘要；`f_tokens` 必须来自真正调用 `_advance_tokens` 的 tokenizer ID 数量。若某个入口目前没有 `valid_at`，它必须显式写 `null`，不能把 `observed_time` 或字符长度冒充生效时间；等有效时间完整透传闭合后再启用非空值。

当前 `tests/test_language_formation_contract.py` 固定 tiny seed，只为让工程用例可重复；唯一 probe 清单位于 `brain3/language_probe.py`，含延迟回忆、换说法、跨情境组合三组各 5 题，分别绑定当前 22 条课堂的源事件 tick。历史缺少墙钟时间，延迟按源事件后的交互数计算。测试在只有两课的 tiny runtime 上顺序调用 15 题，验证同一 F 的事件推进与回执；由于它没有载入完整 22 课历史，不产生有效的活跃主体延迟测量。2026-10-28 已在唯一活跃历史上完成一次真实基线：AMD Radeon RX 6800 XT/DirectML，15 题字面命中 `0/15`，三组各 `0/5`，15/15 回复进入重复诊断，最后一题 40 个 token 全为 `+`，stop 概率约 `1.83e-26–3.22e-26`；事件 tick `110→140`，checkpoint、参数身份和 Memory v14 未改变。该基线保存在唯一 live snapshot 后，不能再把同一题单当作未暴露起点重复运行。回执同时保留两项操作 caveat：推理和首次 snapshot 写入没有从起点持有 canonical lease，且 session marker 使用了固定而非实际墙钟时间；之后已在 lease 下完成 manifest/身份核对，所以它是可追溯的诊断基线，不是干净延迟实验。这个 tiny seed 不创建小梦的第二条经历。其余 `memory_off`、`reset_each_event_training`、`irrelevant-feedback` 和 `exact_surface_repeat` 仍是软件边界测试，不作为语言发展对照线。

#### 12.0.2 参数、状态和记忆的边界

Brain3 的语言基础在当前本地 Teach 阶段不是重新训练整个词法体。`OnlineDialogueTrainer` 只打开同一 F 中已经定义的动态坐标（liquid、homeostasis、recall gate、address scale、stop/self-correction 和 readout bias 等），大部分 encoder embedding 与 `lm_head.weight` 仍继承当前 checkpoint。这样做的含义必须如实记录：一课可以改变连续动力学、记忆读写倾向和输出偏置，但不能宣称一课重新建立 128k 词法空间。若未来需要改变词法体，必须在同一 Brain3BlockLM、同一 checkpoint 合同和正式课程准入下做源头训练，不另造语言模型。

`ThoughtState` 是 F 的连续运行态，不是第二模型，也不是可替代的 Memory。它携带 state、history、query、局部 K/V、recalled bank、timeline 和 speech cursor；普通对话只推进这些值，不写参数。明确 target 到达时才沿现有 `learn_response` 产生可微目标，执行一次 optimizer 更新；更新后 detach 是信用边界，不是把主体重置成新的实例。

`PersistentMemoryStore` 只保存跨事件、跨进程需要保留的 Evidence 和版本身份。它必须保留原始来源事件、观察时间、有效时间、来源跨度/注释和版本历史；候选召回只是当前 F 的输入，不等于模型已经主动回忆。snapshot 保存数值 ThoughtState 和时间线，不能恢复 autograd graph，因此进程重开后没有新的连续信用图时，直接纠正必须拒绝。

#### 12.0.3 语言证据的分级与对照

验收先区分三个层次：

1. **工程闭环：** 事件按顺序进入同一 F；一次真实 backward/clip/Adam 改变动态参数；checkpoint、Memory、snapshot、row、manifest 对齐；reload 后身份和数值状态一致。这只能说明实现可运行。
2. **局部记忆候选：** 同一条历史里的经历经过一段明确记录的事件间隔后，仍能从同一 Memory/ThoughtState 支持回答；记录源事件 tick、后续事件数、Memory 版本、reload 和实际输出。后续节点使用匹配的新题面，避免旧 probe 的再次呈现变成额外练习。原句复读、同轮 cache 命中、snapshot 文件存在和 progress delta 只说明局部过程，不能替代延迟提取结果。
3. **任务限定的语言形成候选：** 同一词/符号在这条连续历史里的多个事件和共同情境中反复出现，之后能在延迟、表面改写或实体替换时处理未见组合；同一组预先固定的 probe 在后续历史节点继续记录，表现与早期记录相比有稳定变化。因为每课同时增加经历、更新参数并推进 Memory，纵向差异反映这段完整经历；单靠它无法把变化归给某一个孤立因素。无关反馈也会写入 Memory，所以解释时要把反馈内容和新增记忆一起考虑。结论只描述任务范围内观察到的语言变化，不把局部结果外推为一般语言、主体性或 通用智能。

阶段 C 沿唯一 F、唯一 Memory 和唯一 checkpoint 的时间线推进。每个教学节点前后记录匹配的 probe 家族和不同题面，并保存事件顺序、实际 F token 数、更新次数、参数摘要、Memory UUID/version、reload 次数、自由生成文本、teacher-forced loss、EOS/截断、源事件间隔和未见组合结果。每次 probe 都推进 ThoughtState；若其经历属于后续连续历史，就更新唯一 live snapshot，但不借此更新参数或 Memory。历史回执是纵向参照：后一节点接着前一节点，参数摘要首尾相接；不复制 checkpoint、tokenizer 或 Memory 来建立第二条路线。测试代码里的 `memory_off`、事件重置、无关反馈和原句重复只验证各自的软件边界。

阶段 C 的实现边界测试保留 `memory_off`、`reset_each_event_training`、`irrelevant_feedback` 和 `exact_repeat` 四类局部条件，分别检查 Memory 写入边界、连续状态切断、反馈与新证据同时进入时间线、以及重复表面句的身份处理。它们不复制模型、checkpoint 或 Memory，也不创建第二条正式经历。

实验期间还固定以下禁令：tiny-runtime 合同未通过前不得触碰约 6.87 GB canonical checkpoint；不得用 holdout、delayed 或 unseen split 选样本、调参、挑 checkpoint；每课不得多于一次 optimizer update；没有明确 target 不得猜测纠正；不能把 loss 下降、参数 digest 改变、Memory 写入或 receipt 成功单独称为语言形成；本地教学累加的 `seen_tokens` 不得冒充正式课程 exact history；教师排好的课程顺序不能写成模型已经自主决定观察、回应或继续思考；不得污染冻结 holdout 或正式训练数据。

### 12.1 本地对话教学收集入口（2026-10-26）

`tools/teach_dialogue.py` 是当前唯一的本地人工教学实现，公开调用只允许通过唯一入口：

`./train_current.ps1 -Action Teach -TrainingArguments @('--question', ..., '--feedback', ..., '--target', ..., '--update')`

这条命令是一次性脚本或历史转录的管理入口，不要求实体在日常交流时切换到独立的“训练模式”。常驻本地对话应保持一个 `OnlineDialogueTrainer`，对每条用户消息调用 `dialogue_turn`：没有 `teacher_target` 时就是普通 `say_turn`，只推进同一 ThoughtState；同一进程内，最近一轮普通发声的连续梯度图会短暂保留，等待下一条明确纠正；人类在下一条消息明确给出纠正目标时，纠正文本先作为普通 user event 进入同一时间线，再由同一个 F 生成 teacher-forced target，唯一 optimizer 执行一次更新。这样目标损失可以沿 question → attempt → feedback → target 的同一条因果图回传到原问题和第一次回答。这里由调用者提供监督目标，不通过关键词或额外路由器猜测“这是不是纠正”。

它复用 `Brain3Runtime` 和现有 dialogue JSONL 形状，按真实顺序保存：

`user question → endogenous attempt → teacher feedback → teacher target`。

问题、模型尝试和老师反馈都进入同一条运行时经历线；只有老师明确给出的 target 带
`train_target=true`。普通聊天推进同一 ThoughtState，但不自动写入长期 Evidence，避免把
所有闲聊都当成稳定事实。明确纠正先按原顺序进入 F，再通过当前唯一 v5
`PersistentMemoryStore` 写入一次可见事实版本；下一次提问仍由同一 F 调用现有
`recall_for()`、回忆表示和共享读出读取它，不设置名字/数学/代码等关键词答案分支。显式
`fact_annotations` 经过原文字符跨度校验后随该纠正一起写入同一 Evidence，声明值必须对应
真实来源跨度。checkpoint、运行时 snapshot 和教学 manifest 都绑定同一 Memory UUID/version；
旧版本 store 必须从带 provenance 的原始 Evidence 语料重建，不能仅改 schema 标签。

默认调用只收集经历，不持有 optimizer、不执行 `backward/step`、不写
`checkpoints/brain3.pt`；JSONL 与 snapshot 由一个原子 manifest 收口，半写入会 fail-closed。
显式 `--update` 才执行一次真实的 teacher-forced backward/clip/step：只打开同一 F 的
liquid/homeostasis/recall gate/stop/readout bias 等动态坐标，冻结大部分继承词法体；更新后
原子替换唯一 checkpoint，并把连续现场 snapshot 写到教学目录。checkpoint 的
training state 复制课程游标、row order、credit 边界、memory identity 和 RNG 作为审计/lineage
字段；这些字段不把本地教学 checkpoint 伪装成正式课程的 exact-resume 位置。正式课程仍只按自己的
合同选择 fresh/exact；current-contract checkpoint 禁止走本地教学更新，避免产生无法恢复的混合位置。
online receipt 单独记录动态坐标 Adam 的起点与参数摘要，下一次 Teach action 按参数名恢复同一 Adam，
而不是从零重建。该路径是唯一入口的显式本地 action，不改变“唯一 F、唯一 checkpoint、单一入口”的定义；
每课都会写一次 18GB checkpoint，它是本地连续学习试验，不是能力、泛化或长期记忆的证明。更新前先写
`*.online_pending` 标记；反馈事件的 Memory 提交先于参数 checkpoint，随后按 row、snapshot、manifest 收口，
最后清除 pending。若完整 row/snapshot/manifest/checkpoint/Memory 身份证明同一经验、只剩最后的 pending
删除失败，下一次入口可以幂等清除；若 Memory 已推进而 checkpoint 或任一提交身份不一致，当前 trainer
会 poison，pending 保留，必须从 canonical checkpoint 与同一 Memory 身份重新核对，不能拿旧 snapshot 配
新权重，也不能静默猜测如何回滚。

普通对话接口要求纠正紧跟在最近一次 user→assistant 完整回合之后；同一进程内它现在沿着这四个真实事件保留的连续图做一次直接信用更新，并在回执中记录 `credit_assignment.mode=connected_live_span`。runtime snapshot 能保存数值状态和事件顺序，但不能把 PyTorch autograd 图从磁盘重新生出来；因此重新打开进程后若没有新的连续信用图，接口会拒绝纠正，而不是把旧回答错误地归因到当前状态。一次 `collect_experience(..., trainer=...)` 在同一调用内也使用同一跨度。这个闭环仍不等于泛化、长期在线恢复或 通用智能 证据。

## 13. 禁止的架构方向

以下设计不进入主线：

- MoE / 多专家认知体；
- 为不同能力建立独立 answer network；
- 旧 HardEpisodeLedger / Brain3EpisodicRuntime 作为正式 runtime；
- Fusion 作为第二项目或第二认知核心；
- 同时保留 working / latest / best / candidate 模型；
- 用调用处兼容分支维持两套语义；
- 用反复测试代替读取明确代码；
- 把“更多 tick”直接等同于“更聪明”；
- 把 synthetic sensory 结果描述成自然世界能力；
- 把 append external memory 描述成已经理解；
- 因知识库增大而自动 widening F。

## 14. 当前已知限制

- 同一 F、连续状态、接口与目标检查通过不证明真实学习、可靠泛化或 通用智能；自然预训练仍会把统计知识写入权重，外部记忆设计不自动消除这一点。
- 旧权重已经经历过记忆/对话阶段的旧执行路径，但其失败基线不能证明当前修复目标已训练。阶段元数据不能替代能力证据。
- 当前只支持候选内多拍读取；自主行动、在线信用更新、跨候选主动回忆、生效时间完整透传与真实来源监督仍需闭合。
- 更多 ticks 的收益不保证单调；结构增长只增加容量；多模态自然任务证据仍不足。
- token/KV 随经历增长，终身资源边界、语义保持压缩与跨库崩溃恢复仍未完成。边思考边交流的接口已经接通，何时思考或发声仍非已学会的自主策略。
- 详细执行边界见 §3.0.2–§3.0.4；现行进度与硬件准入分别看施工表和本地准备回执。

## 15. 权威文件边界

- `docs/BRAIN3_ARCHITECTURE.md` 是唯一架构与目标定义，回答“是什么、为什么这样设计、约束是什么”。
- `docs/PROJECT_ROADMAP.md` 是唯一任务与进度来源，回答“现在做什么、做到哪、完成标准是什么”。
- `docs/UNIFIED_TRAINING_PLAN.md` 承接设计，记录当前统一课程的参数、准入和执行步骤；不得另定义模型。
- `docs/CODE_LOGIC_AUDIT.md` 记录有范围的源码审查证据和未闭合项；JSON 元数据、冻结清单及恢复/准入回执分别承载实际检查证据，不能被源码封印替代。
- `docs/history/` 存 Git 跟踪的历史叙述与归档索引；`history/` 存本地旧材料、只读恢复包和退役源码文本。两者均不提供当前任务或训练指令。

若代码与定义冲突，应定位错误源头并修正唯一源定义；不得创建另一套解释或并行实现。历史材料与位置变更统一从 [归档索引](history/README.md)查阅。
