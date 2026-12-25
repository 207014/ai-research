---
id: proj-ext-test
title: "D:\\试验 — SLC/LIFE 连续自学习体与已证伪清单（含 seed 接合与 _archive）"
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "自研智能种子工作区：11,786 文件 / 20.2 GB（不含 seed 接合 10.45 GB）。SLC-1/2 文本 test 3.00/3.16 胜 bigram 4.09；LIFE v5 逐流恢复 smoke 30,000 事件/117 更新；算术 0/19、细胞模型 6.93 输 unigram 6.22；局部误差/随机反馈/纯观测因果已否。10 篇 md 与关键 Rust 已抢救。"
tags: [连续生命, SLC, LIFE, 自研模型, 已证伪, 负结果, 细胞模型, 因果]
source_paths:
  - D:/试验
  - D:/试验/README.md
  - D:/试验/FINAL_ARCHITECTURE.md
  - D:/试验/CAUSAL_CORE.md
  - D:/试验/seed
  - D:/试验/verify
  - D:/试验/_archive
  - D:/试验/方程.txt
  - D:/试验/real_world.txt
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 7
  notes: "读全文：README、FINAL_ARCHITECTURE、CAUSAL_CORE、seed/README、seed/BASELINE_AUDIT；seed/DESIGN 读 §1–§2、§10.1、§11（其余未读）；verify/theory_certificates.json 读 29 条中的 16 条完整记录；fwd_ref.py/cmp.py/theory_checks.js 未读；seed 其余 Rust 源码、logs、_archive 未读；10 篇 md 中 _archive 的 2 篇与 seed/tmp 的 2 篇仅复制。"
deletion_readiness: partial
what_would_be_lost: "若现在删 D:\\试验，会永久失去未进库部分：(1) _archive/ 11,773 文件 / 19,184,914,926 B（17.87 GB）的历史失败实验、旧快照与 checkpoint：pre-seed-20261127 13.33 GB、engine-v18 1.00 GB、v20-H-failed/v21-I-failed/v23-K-world-failed/v24-L-paired-failed 各约 0.52 GB、v22-J-contract-failed 0.60 GB、crp-fast-memory-failed 0.19 GB、crp-smoke-failed 0.15 GB、slc-v2-serial-pretrain-partial 0.15 GB 等；均未复制。(2) seed 接合目标 C:\\Users\\<user>\\Documents\\Qoder\\2026-11-24\\350f7d2e\\lifelong-cell 的 14,442 文件 / 11,216,250,147 B（10.45 GB）中除 3 篇 md 与 6 个 Rust/配置与 verify 4 文件外的全部内容：seed/logs 数百个 .lfc/.json、seed/data（含 1 GB 文本语料来源/清单）、seed/target、seed/src 其余 Rust（bin/slc.rs 118,187 B、gpu/mod.rs 50,416 B 等）；删除 D:\\试验\\seed 接合点本身可能只删链接也可能触及目标，必须先单独判定。(3) 根目录 real_world.txt 1,000,000,000 B 原始语料（BASELINE_AUDIT 记 SHA-256 0947215b…600ee59），以及 方程.txt 237,320 B 旧引擎数学/实现蓝图，均未复制；语料生成器 _archive/python-version/corpus.py 未复制、未验证可重放。(4) verify/cpu18.json 与 gpu18final.json 各约 15.6 MB 原始对拍结果、seed 的 11 份 seed/tmp 旧版文档之外的归档文档未进库。"
reproduce: |
  1) 读 code/proj-ext-test/docs/README.md（唯一目标、当前实现、SLC-2 首轮正式结果、LIFE v4/v5 smoke）→ docs/FINAL_ARCHITECTURE.md（§1 证伪/保留清单、§2 唯一对象、§6 预注册门 P1–P5、§9 SLC 结果、§10 LIFE 合同）→ docs/CAUSAL_CORE.md（CPC-1 未实现规格）→ docs/seed/{README,DESIGN,BASELINE_AUDIT}.md。
  2) 复算证书：verify/theory_certificates.json 有 29 条记录（linear_rank_bound、xor_needs_interaction、delayed_credit_bound、identifiability_counterexample、causal_invariance_counterexample、composition_coverage 等）；理论校验脚本在 verify/theory_checks.js（原文称对应旧 Rust seed 6 项单测），本卡未实跑。
  3) 重建 SLC/LIFE 训练需 Rust/cargo 与 GPU（RX 6800 XT 为 BASELINE_AUDIT 记录）：原命令见 docs/README.md:51-80（`cargo test --release`、`cargo run --release --bin slc -- train --events 17653048 --state logs/slc-v2.json --seed 13`、eval/life 等）。seed 完整源码在接合目标，库内只存 6 个关键文件（credit/cpc/model/stream/forward.rs + Cargo.toml），不能离线编译。
  4) 若原目录已删，只能按 docs/FINAL_ARCHITECTURE.md §10 的 24 字节记录/256 事件窗口/75:25 回放/逐流游标合同重写；语料 real_world.txt 与日志/权重不在库内，不能复现原读数。
references:
  - "D:/试验/FINAL_ARCHITECTURE.md（唯一现行架构契约，§1–§10）"
  - "D:/试验/CAUSAL_CORE.md（CPC-1 统一规格，未实现）"
  - "D:/试验/seed/DESIGN.md（最小终身细胞模型施工图 v0.4）"
  - "D:/试验/seed/BASELINE_AUDIT.md（baseline 偏差审计）"
  - "D:/试验/方程.txt（旧引擎方程蓝图，237,320 B，未复制）"
  - "D:/研究（FINAL_ARCHITECTURE.md §1.2 列为可复用的精确外存、MDL 付费与证据纪律来源；00 号引用本目录证书）"
  - "D:/幻梦（FINAL_ARCHITECTURE.md §1.2 列为必须保留的「同一主体、真实后果回流、外壳不替主体作答」原则来源）"
salvaged_code:
  - "code/proj-ext-test/docs/README.md"
  - "code/proj-ext-test/docs/FINAL_ARCHITECTURE.md"
  - "code/proj-ext-test/docs/CAUSAL_CORE.md"
  - "code/proj-ext-test/docs/seed/README.md"
  - "code/proj-ext-test/docs/seed/DESIGN.md"
  - "code/proj-ext-test/docs/seed/BASELINE_AUDIT.md"
  - "code/proj-ext-test/docs/seed/tmp/FINAL_ARCHITECTURE-before-v4-20261127.md"
  - "code/proj-ext-test/docs/seed/tmp/README-before-v4-20261127.md"
  - "code/proj-ext-test/docs/_archive/cpc-rust-premature-20261127/CPC_IMPLEMENTATION.md"
  - "code/proj-ext-test/docs/_archive/crp-v1.1/CORE_MODEL.md"
  - "code/proj-ext-test/verify/theory_certificates.json"
  - "code/proj-ext-test/verify/theory_checks.js"
  - "code/proj-ext-test/verify/fwd_ref.py"
  - "code/proj-ext-test/verify/cmp.py"
  - "code/proj-ext-test/seed/Cargo.toml"
  - "code/proj-ext-test/seed/src/credit.rs"
  - "code/proj-ext-test/seed/src/cpc.rs"
  - "code/proj-ext-test/seed/src/model.rs"
  - "code/proj-ext-test/seed/src/stream.rs"
  - "code/proj-ext-test/seed/src/forward.rs"
cleanup_candidate: true
cleanup_reason: "18.83 GB（另 seed 接合目标 10.45 GB），其中 _archive 17.87 GB 是失败实验 checkpoints/旧快照；核心文档、证书与关键 Rust 已抢救。deletion_readiness=partial：logs/data/real_world.txt/方程.txt 与大部分源码未入库；先处理 seed 接合点并补搬后再删，勿直接删链接误伤目标。"
---

## 是什么

`D:\试验` 是「连续自研智能种子」工作区：目标是造一个自研、连续存在、会随经历改变想法的终身学习主体（`README.md:3-7`）。唯一现行架构契约为 `FINAL_ARCHITECTURE.md`（SLC-4 / SLC-2 / LIFE v5）；`CAUSAL_CORE.md`（CPC-1）是**尚待实现**的下一研究规格（`README.md:15-18`、`CAUSAL_CORE.md:3-4`）。

目录构成（2026-12-18 实测）：
- `_archive/`：17.87 GB 历史失败实验、旧版本、checkpoint、源码；包括 `crp-v1.1`（CRP v1.1 封存为负证据/基线）、`pre-seed-20261127`（13.33 GB 旧种子快照）、`engine-v18`、v20–v24 失败尝试、`python-version`、`slc-arithmetic-negative`、`slc-v2-no-replay-forgetting` 等。
- `seed`：**Junction（目录接合点）**，指向 `C:\Users\<user>\Documents\Qoder\2026-11-24\350f7d2e\lifelong-cell`，默认 `Get-ChildItem` 不跟随；目标本身实测 14,442 文件 / 11,216,250,147 B（10.45 GB）。当前代码/日志/checkpoint 在此。
- `verify/`：理论证书 `theory_certificates.json`（29 条）与 `theory_checks.js`、`fwd_ref.py`、`cmp.py`、两份约 15.6 MB 的 cpu18/gpu18 对拍结果、win64/win128.bin。
- 根文件：`README.md`、`FINAL_ARCHITECTURE.md`、`CAUSAL_CORE.md`、`方程.txt`（237,320 B 旧引擎方程蓝图）、`real_world.txt`（1,000,000,000 B 语料，SHA-256 记于 `BASELINE_AUDIT.md:17`）。

## ★ 原理（它为什么这么做 / 机制是什么）

### 1. 唯一目标与六段闭环

`README.md:5-13`：唯一核心循环「持续状态与时间 → 感知/回忆 → 预测 → 行动或表达 → 真实反馈 → 更新理解与行为 → 保留 → 再次验证」。细胞、分裂、进化、能量、稀疏、GPU、Transformer 都只是手段，任何手段只有证明能让主体学得更好、更省、更稳才保留。`FINAL_ARCHITECTURE.md:4-5`：一个主体、一个状态、一个预测目标、一个更新规则、一个读出；经历精确保存、旧经历可回放；失败即归档、不调参续命。

### 2. 被证伪/不再作为主核心的路线（`FINAL_ARCHITECTURE.md` §1.1）

| 路线 | 关键读数/结论 | 出处 |
|---|---|---|
| 固定手工特征 + RLS 的 CRP | 文本 test 4.3357 vs 全量 bigram 4.0937 仍差；算术 9/19→0/19（`_archive/crp-v1.1` 封存） | `README.md:41-47`、`FINAL_ARCHITECTURE.md:11` |
| HOPE 风格快记忆 | 源公式不相容；fastmem v1 同数据 bigram 4.6703、模型 5.2400 未过门 | `FINAL_ARCHITECTURE.md:12` |
| 纯局部 Hebbian/局部预测误差 | 知识库多组证据一致显示无法形成合取与远端信用（另见证书 `delayed_credit_bound`：λ=0.5、k=8 信用 1/256 < 0.01） | `FINAL_ARCHITECTURE.md:13` |
| prompt 塞记忆 | Brain3 四套 0/30 | `FINAL_ARCHITECTURE.md:14` |
| 纯生存细胞模拟 | 幻梦长期回执中文字与指令能力未形成 | `FINAL_ARCHITECTURE.md:15` |
| 把测试绿/结构数/loss 下降当能力 | 违反验收口径；生长必须在通过 P1 后才允许 | `FINAL_ARCHITECTURE.md:16,95` |

知识库/研究线重复确认：`D:/研究/00-…:29-34` 引用本目录「纯局部 Hebbian/局部预测误差不行」「随机反馈矩阵不是真梯度」「回放是保持必要条件」等为同源证据。

### 3. 保留的强证据与预注册门（`FINAL_ARCHITECTURE.md` §1.2、§3–§6、§9）

- 小型梯度训练网络在字节预测上明显赢 bigram；顺序单遍仍可学习；精确保存旧经历并少量回放可恢复大部分遗忘；长训会损失可塑性需持续反传式少量单元重初始化；`D:\研究` 的精确外存/MDL/证据纪律可复用；`lifelong-cell` 的数据封印、算术流、unigram/bigram 基线可复用；`幻梦` 的「同一主体、真实后果回流、外壳不替主体作答」保留（`FINAL_ARCHITECTURE.md:18-25`）。
- 唯一对象（SLC-1）：`p_θ(x_{t+1}|x_{t-W+1:t})=g_θ(φ(x_{t-W+1}),…,φ(x_t))`；φ=可学习字节嵌入（256×24）、W=16、g_θ=两层小型非线性网络、256 类 softmax、下一事件交叉熵；状态=滚动上下文、参数、优化器、精确外存、回放游标；无固定手工特征/RLS/预装规则（`FINAL_ARCHITECTURE.md:29-41`）。初版约 77,248 参数（嵌入 6144、隐层 384→96 36864、96→96 9216、输出 96→256 24576、偏置 448）。
- 学习闭环：读真实事件→当前参数预测→真实下一事件 CE 梯度→更新→append-only 精确外存→固定比例混入旧经历回放（5% 分层保存，批内 1/4 回放，回放必须来自当前 checkpoint 之前）→checkpoint 逐位续训→只在留出收益 > 描述成本时增长（`FINAL_ARCHITECTURE.md:59-83`）。
- 预注册门 P1–P5（`FINAL_ARCHITECTURE.md:85-101`）：P1 test CE ≤ 同前缀 bigram − 0.50 bits/byte；P2 顺序单遍 vs 打乱多遍差 ≤ 0.20；P3 学新领域后旧领域退步 ≤ 0.30；P4 多轮切换后末轮学习损失不比首轮差 0.20 以上；P5 未过 P1 禁生长、过后按 MDL 门。停止条件：P1 未过即归档该实现、停训、不调 lr/层数/窗口续命。`README.md:126-136` 同口径并称「测试绿只证明实现不变量，不证明智能」。

### 4. CPC-1：泛化与跨任务理解的统一规格（尚未实现）

- 任务族 `T=(O,A,G,D)`，泛化三层：统计泛化、组合泛化、因果泛化；跨任务理解要求第三层（`CAUSAL_CORE.md:11-28`）。
- 理解的操作性定义：同一潜在机制模型同时满足 6 条（预测未见观测、预测未见干预、组合已学机制完成新目标、同构不同表面迁移、学新后保留旧机制、少量新经历迁移）；任一缺失只能称预测/记忆/拟合（`CAUSAL_CORE.md:30-41`）。
- 唯一状态动态同构图 `S_t=(V_t,E_t,Λ_t)`；U 六子步（绑定/关系/转移/读出/结构事务/追加 trace）；单一生成模型含显式 do 动作条件转移（同一状态批量评分多动作）、观测解码、目标条件策略 `Q_θ(S_t,G_t,a)`、程序即子图；不设独立 reward model/记忆代理（`CAUSAL_CORE.md:43-127`）。
- 因果识别七条件与**完美干预覆盖硬前提**；纯观测只能到马尔可夫等价类；LIFE v4 仅作动作后果与续训证据，未证明结合/关系绑定/组合泛化/因果识别/迁移/程序抽象/语言数学视觉（`CAUSAL_CORE.md:128-142,267-271`）。
- 二部分 MDL：`L(D)=L(k)+L(θ|k)+L(D|k,θ)`；Elias gamma 结构码、float32 位模式参数码 32P、四块验证（各 1024 事件）预顺序 MDL 严格下降才提交，否则回滚；v1 权重 β=λ=λ_p=1（`CAUSAL_CORE.md:144-194`）。预注册验收裕量：未见组合 NLL 低 ≥0.10 bits/event 且 exact 高 ≥10 个百分点；未见干预低 ≥0.10；同构迁移少 2 倍经历；旧任务退化 ≤0.05（`CAUSAL_CORE.md:217-222`）。
- 最小初始结构：一个无语义连续节点、空边集、空程序集、append-only trace、一个通用读出（`CAUSAL_CORE.md:255-265`）。
- 13 节闭审补丁：n 元交互须角色位因子节点 + n 条参数边（XOR3 三阶 Möbius 系数 4）；首次绑定用 trace 位置键，切分未验证；因果仅 MEC；MDL 可算性 32P，top-k 是近似；对齐研究六项条件（`CAUSAL_CORE.md:287-305`）。**LIFE v4/v5 与 DSS 试验未实现 CPC-1；`README.md:17-18` 明说尚未实现。**

### 5. 最小终身细胞模型（`seed/`，lifelong-cell）

- 目标（`DESIGN.md:10-21`）：稀疏、局部、异步到期的细胞组成单一主体，同一状态递推 + 窗内精确信用 + 窗外资格迹，从经历中学习；无预训练权重、第二答案网络、回放池或固定上下文窗口；生物只作局部、异步、稀疏、可生长参照，不是模拟脑区。`DESIGN.md:23-31` 非目标：不是 通用智能/意识；不承诺无限显存或终身精确梯度；不把节点数/loss/digest/测试绿/单次留出下降当「学会」；GPU 只支持固定图窗口，分裂/凋亡在 CPU。
- 旧底座审计（`seed/BASELINE_AUDIT.md:19-63`）：7 项实现偏差，包括 CPU 梯度不按窗清零污染更新、反馈矩阵 B 出生随机固定而无更新路径⇒不是精确实梯度而是反馈对齐近似、v16b 稳态未实现、GPU gb2 批归约少除 batch、训练跳过每块末字节而测量逐字节、checkpoint 不含 RNG/pending/eligibility/tape、GPU 吞吐含主动 sleep；数据侧 `real_world.txt` 1 GB 去重缺失/held-out 切片在尾巴等。
- 新原型修正（`BASELINE_AUDIT.md:88-92`）：分裂按合格单元数归一终止正反馈克隆；分裂分配递归/输入接触而非复刻；出生保证每输入维至少一个接触；出生偏置换 U(θ+0.05,0.4) 防 tanh 饱和；不再在正式路径调用低方差偏置衰减；语料只是 smoke 子集（`full_build_ready=false`）。

## ★ 怎么实现（方法、命令、参数、阈值）

### 1. 当前 SLC/LIFE 实现（`README.md:20-37`、`FINAL_ARCHITECTURE.md` §10）

- 单一对象 **SLC/LIFE v5**：16 字节快速上下文 + 64 维连续递归状态；可学习字节嵌入；两层小型非线性网络；256 类 softmax 下一事件预测；约 99,236 参数（含 9 动作 × 4 身体位置后果头）；下一字节与动作条件后果联合 NLL；全局梯度更新；精确保存全部经历；LIFE 有有效片段按 25% 回放、warmup/无有效片段 100% LIFE；可塑性维护与 MDL 生长门尚未实现；五流独立序号索引与回放游标、checkpoint 提交清单/崩溃尾部恢复；精确 16 字节 context 字面索引与决策前 top-k 唤醒；完整 24 字节 exact 记录重复记账（不删历史、不改变权重）；原子 checkpoint、逐位续训、`idle` 静默推进。
- 不用：固定手工交互特征、RLS、外部预训练模型、prompt 记忆、任务专用分支（`README.md:37`）。

### 2. LIFE v5 合同与参数（`FINAL_ARCHITECTURE.md:152-223`）

- 观测：`World::observe(energy)` 返回 29 维（身体位置 4 基底 + 4 个可见槽各 6 维 + 能量 1 维），按语义分别量化：position/3、flag 原值、attr/4、relation/20、energy/2；每 tick 29 个观测字节进同一内容头：前 28 字节预测下一观测字节，第 29 字节只推进状态、不计内容损失。
- 动作：9 个动作（WAIT=0，1–8 为四可见槽的左右 MOVE），同一共享隐表示读出 9×4 类身体位置分布；探索率 `1/sqrt(1+t)`；平手按固定动作代码；动作直接条件化后果头。
- 事件与梯度窗：每条经历 24 字节（16 字节 context、内容目标、动作、后果、来源、目标位置、合法动作掩码、content mask）；来源 `PRETRAIN/WORLD/SELF/REPLAY/IDLE`；每 256 个实际事件结算一次梯度窗；窗内固定真实轨迹精确 BPTT、跨窗保留数值状态（截断 BPTT，不宣称无限跨度）；五来源各维护独立 8 字节全局事件序号索引 `.stream0`…`.stream4`；LIFE 回放从 World 索引取来源连续 85 条（起点独立游标，越界回绕 0，严格 < 窗口起点 World 计数 `N_W_start`）；读取后克隆标记 `REPLAY`、回放 clone 不写 exact 事件、零状态独立上下文滚动；有效回放时 `0.75*LIFE + 0.25*REPLAY`，`N_W_start<85` 时该窗退化为 `1.0*LIFE` 并在 `replay_updates` 区分。
- 16 字节 exact context 索引：内存 HashMap 值为全局事件序号；加载/commit 前缀校验后重建；`wake(context,k,E)` 要求 `0≤E≤event_count`，桶内二分返回最近 k 条，越界拒绝；Replay clone 禁止入 exact；查询只读，不更新参数/游标/指纹。**仅是字面完全匹配，不是语义/状态相似检索，未接入预测。**
- 静默：`slc idle` 强制 WAIT 走真实 `World::step(WAIT)`、记录 `IDLE`、推进世界/时钟/事件账，但不进 LIFE 梯度窗、不算学会等待；`IDLE` 不参与回放。
- checkpoint v5：模型、优化器、WorldState、能量、上一动作、观测游标、状态、未满梯度窗、窗口起点状态/事件数/逐流计数、五流游标、RNG、来源信息 + exact/replay/五索引已提交 SHA；提交顺序 flush+fsync 数据文件→fsync `checkpoint.pending`→rename→fsync 父目录；加载校验已提交前缀 SHA、截断未提交尾部；v4 旧 checkpoint 拒绝静默续训。
- 训练/评测命令（`README.md:51-80`）：

```bash
cd D:\试验\seed
cargo test --release
cargo run --release --bin slc -- train --events 17653048 --state logs/slc-v2.json --seed 13
cargo run --release --bin slc -- eval --state logs/slc-v2.json --split valid
cargo run --release --bin slc -- eval --state logs/slc-v2.json --split test --test-sha256 e102f5c0a3b7e474212a45b2fdb1e51ce7e5606b20d2e6d05b9ff5358187b461
cargo run --release --bin slc -- life --init-from logs/slc-v2.json --state logs/slc-life-world-v1.json --ticks 65536 --seed 13
cargo run --release --bin slc -- life-eval --state logs/slc-life-world-v1.json --ticks 32768 --seed 101 --control-from logs/slc-v2.json
```

### 3. 理论证书（`verify/theory_certificates.json`，29 条；已读 13 条原值）

| 证书 | 原值/结论 |
|---|---|
| `linear_rank_bound` | target_rank 8、bottleneck_rank 4、composite_rank 4；`rank(WB) ≤ min(rank W, rank B)`；identity_not_representable=true |
| `xor_needs_interaction` | design_rank 3；best_additive_fit [0,0,0,0]；residual_energy 4；linear_additive_impossible=true（+/-1 标签下 XOR 与 span{1,x1,x2} 正交） |
| `memory_reset_counterexample` | early [0,1]、recent [1,1,1]、reset 后 [1,1] 不可区分而所需动作不同；guaranteed_policy_exists=false |
| `delayed_credit_bound` | λ=0.5、k=8；credit 0.00390625（=1/256）；threshold 0.01；above_threshold=false |
| `energy_feasibility` | initialEnergy 5、intake 0、cost 1 ⇒ 5 tick 后死；infinite_life_possible=false；必要条件是平均摄入 ≥ 平均计算+修复+生长成本 |
| `identifiability_counterexample` | observations [0,0]、optimalActions [0,1]；deterministic_policy_best_accuracy 0.5；information_sufficient=false |
| `causal_invariance_counterexample` | 训练 x→y:1,2,3；目标 x=−1,−2 时 observational_loss 3、causal_loss 0；只拟合观测的规则 OOD 失效 |
| `prediction_reward_dark_room` | 按预测奖励：dark_room 0 > forage −1 选暗室；按生存奖励：forage 1 > dark_room 0 选觅食 |
| `hard_survival_constraint` | A 收益 [100,−102] 能量到 −1 不可行但贴现效用 8.2；B 可行效用 0.19；无约束选 A、可行集内选 B |
| `pathwise_energy_counterexample` | gains [2,−3,2] 总和 +1，但前缀到 −1 不能存活；正总量不保证逐拍活 |
| `growth_lifetime_roi` | useful_growth 净 +7 接受；tumor 净 −1 拒绝 |
| `readout_gap_nonidentifiability` | observed_gap 0.29 有三种并列解释（非凸未收敛/分布不同/特征信息少）；unique_cause_identified=false |
| `structure_search_bound` | p_min 0.01、δ 0.05 ⇒ 299 次试验以 1−δ 达最优（有限平稳结构类、独立正概率提议、精确真实效用接纳） |
| `failure_budget_allocation` | total_delta 0.05 分给 prop/select/safe/opt/stable 各 0.01；per_step_safe_delta 0.0001；不能重复用一个 δ |
| `sufficient_statistic_limit` | 序列 [1,0,1] 与 [1,1,0] 计数相同 [2,2]；计数不保位置/关系信息 |
| `composition_coverage` | 只见过 {0}→0、{1}→1；未见 {0,1}→1 在没见过组合样本下不可识别 |

其余 13 条（`energy_feasibility` 等之外）未逐条读取，原始 JSON 已复制：`code/proj-ext-test/verify/theory_certificates.json`。口径提醒：这些来自带能量变量的模拟主体；`D:/研究/66-…:230-254` 明确只作有限预算下硬约束的数学例子，**不取「摄入/死亡/能量账」作生命的必要条件**（能量是手段，12-12 撤回，另见 `00-…:24` 与 `66-…:218-230`）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 全部为项目自研规格与内部证据：`FINAL_ARCHITECTURE.md`、`CAUSAL_CORE.md`、`seed/DESIGN.md`、`seed/BASELINE_AUDIT.md`、`方程.txt`、`verify/theory_certificates.json`。已读段落**未见外部论文 URL 引用**；`seed/DESIGN.md` 生物参照仅为局部/异步/稀疏/可生长，未逐条核外部文献，不能编造。
- 跨项目：`FINAL_ARCHITECTURE.md:18-25` 明确列 `D:\研究`（精确外存、非 i.i.d. 边界、MDL 付费、证据纪律）与 `幻梦`（同一主体、真实后果回流、外壳不替主体作答）为保留来源；`D:\研究\00-总索引-现行唯一入口-v0.1.md:28-36` 反向引用本目录 `FINAL_ARCHITECTURE.md`、`verify/theory_certificates.json`、`seed/BASELINE_AUDIT.md`。

## ★ 完成了什么（状态 + 可复算读数）

**已封存基线/已归档主路径**：CRP v1.1 与 HOPE 风格快记忆等归 `_archive`，README 明说不再作为主训练入口、不局部调参续命（`README.md:39-47`）。

| 实验/实现 | 实测读数 | 出处 |
|---|---|---|
| SLC-1 首轮正式 | 17,653,048 事件、约 77k–86k 参数、test CE 2.9974 vs 同前缀 bigram 4.0937（优势 1.0963 bits/byte，P1 通过）；文本后学算术 2,000,000 事件，文本 test 3.1075（退步 0.1101 ≤0.3，P3 通过）；**算术 0/19** | `FINAL_ARCHITECTURE.md:144-150` |
| SLC-2 连续状态版 | 86,528 参数、全量 17,653,048 事件、68,958 步；train CE 2.0129；valid CE 3.2554（bigram 4.1825）；test CE 3.1626（bigram 4.0937，优势 0.9312，P1 通过）；学算术后 25% 回放文本 test 3.0212（P3 通过），算术 0/19；无回放对照 test 退到 7.7981（已归档） | `README.md:82-92`、`FINAL_ARCHITECTURE.md:136-142` |
| SLC-2 尚未执行 | P2（顺序单遍 vs 打乱多遍）、P4（长期可塑性）、动作/本体感觉、内容寻址记忆、自输出回流未执行，不宣称通过 | `README.md:92` |
| LIFE v4 真实 World smoke（旧 270 事件近似窗，仅留痕） | 99,236 参数；65,536 tick 单流、7,281 次更新；未见 seed 101：trained outcome NLL 1.0673 / 目标到达 0.6541；random-legal 1.3600 / 0.2484；frozen-pretrain 2.0000 / 0.2495；合法盲选目标到达约 0.2501；中途 SAVE/LOAD 指纹一致 | `README.md:102-112`、`FINAL_ARCHITECTURE.md:190-203` |
| LIFE v4 与 256 事件合同对齐 smoke（2026-11-28） | 重编主二进制后 1,000 tick：30,000 事件、117 更新（floor(30000/256)）、116 次有效回放 + 1 次 warmup LIFE-only；最终 window_start_event_count=29952，剩 48 事件；直接运行与 7+993 续训 fingerprint 均 `5e36d11f…55295ced`、checkpoint SHA `3d2089fb…981631fd`；cargo test 10/10 通过 | `FINAL_ARCHITECTURE.md:205` |
| LIFE v5 逐流游标 smoke | 1000 tick 仍 30,000 事件、117 更新、116 World 回放；World 索引计数 30,000、窗口起点 World 计数 29,952、游标 9,860；fingerprint `482a3347…736c0d7b`、checkpoint SHA `e9095a82…a4f8242023`；cargo test 21/21 通过，覆盖逐流游标/回绕/未来泄漏/索引语义快照篡改/未提交尾部恢复/v4 拒绝 | `FINAL_ARCHITECTURE.md:207`、`README.md:114-124` |
| 字面 context 唤醒 smoke | 同一路径保持 30,000 事件/117 更新/116 回放；唯一 context 键 7,264 个；最终边界 top-k 探针命中 0；19/19 测试；只证字面完全匹配索引，不证语义/状态相似召回、预测集成、旧任务保持或 通用智能 | `FINAL_ARCHITECTURE.md:209` |
| 完全重复记账 smoke | 以完整 24 字节 exact 记录为键；30,000 事件/117 更新/116 回放，唯一键 13,684、重复 16,316（N−U）；exact SHA 仍 `52c829f1…5d9ef4c7`，fingerprint/checkpoint SHA/训练指标不变；21/21 测试通过，不证独立证据减计/语义重复/可靠性 | `FINAL_ARCHITECTURE.md:211` |
| 细胞模型 lifelong-cell（`D:\试验\seed`） | 完整 smoke 实际消费 16,553,048 事件、累计 17,653,048 事件、275,828 窗、833.871 s；2,547 次分裂、0 凋亡、0 数值修复；终点 2,548 细胞、7,642 递归边、16 输入接触；全量终点 valid CE 7.2301、test 7.1640。**按 valid 早停最佳**（`logs/life-best.lfc`，1,115,000 事件，SHA 6266784f…）：valid 6.995367、test 6.930033、142 细胞、424 递归边、2,870 参数；仍差于 unigram 6.2179（valid）/6.1833（test），更未达到比 bigram 低 0.10 的预注册线；最终回归 87/87 通过。**工程闭环/稀疏生长/续跑/跨实现对账已验，强学习/生物级学习未验** | `seed/DESIGN.md:446-460`、`seed/BASELINE_AUDIT.md:88-93` |
| 旧 GPU 基线审计 | RX 6800 XT 5/5 对拍过（最大状态相对误差 1.80e-7、参数 4.00e-8、eligibility 2.59e-7）；dispatch 646→259；吞吐 0.296225 MiB/s（N=1024,T=64,batch=1）；P95 3.4998 ms 未达 ≤0.25 ms | `seed/BASELINE_AUDIT.md:80-84` |
| 新原型分裂修正前的失败 | 逐细胞独立分裂概率造成正反馈克隆，100k 稀疏运行从 1 细胞长到 1,532 细胞而 held-out 不改善；接触分配修正后 1.1M 事件 142 细胞/424 递归边/16 输入接触，valid CE 7.0199 vs 断开输入覆盖基线 7.1556 | `seed/BASELINE_AUDIT.md:88-90` |
| CPC-1 / 因果 | **未实现**；纯观测不可识别因果方向（证书 counterexample）；完美干预覆盖是硬前提，当前 LIFE v4/v5 不满足，只能报告预测，不能称因果理解 | `CAUSAL_CORE.md:128-142,267-271,287-305`、`verify` 证书 |

**本卡抢救产物（2026-12-18 实测）**：`code/proj-ext-test/` 共 **20 文件 / 241,302 B**（另加 manifest）——10 篇 md（116,468 B，含 `_archive` 2 篇与 `seed/tmp` 2 篇历史版）、verify 4 文件（`theory_certificates.json`、`theory_checks.js`、`fwd_ref.py`、`cmp.py`）、seed 6 文件（`Cargo.toml`、`credit.rs`、`cpc.rs`、`model.rs`、`stream.rs`、`forward.rs`）。逐文件 SHA-256 与原件一致 0 mismatch（`_SALVAGE_MANIFEST.json`）。`.pytest_cache/README.md` 属工具缓存未复制。

## 到哪一步（事实层）

- 2026-12-18 PowerShell 实测：`D:\试验`（默认递归，不跟随接合点）**11,786 文件 / 5,220 目录 / 20,216,540,691 B（18.83 GB）**，顶层 mtime 2026-11-28 02:11。
- 顶层：`_archive` 11,773 文件 / 19,184,914,926 B（17.87 GB）；`verify` 8 文件 / 31,350,781 B（0.03 GB，其中 cpu18.json 15,685,313 B、gpu18final.json 15,633,141 B）；根文件 5 个：`README.md` 8,541 B、`FINAL_ARCHITECTURE.md` 17,291 B、`CAUSAL_CORE.md` 11,832 B、`方程.txt` 237,320 B、`real_world.txt` 1,000,000,000 B。文件数校验：11,773+8+5=11,786；字节校验：19,184,914,926+31,350,781+8,541+17,291+11,832+237,320+1,000,000,000 = 20,216,540,691。
- `seed` 是 **Junction**，LinkType=Junction，Target=`C:\Users\<user>\Documents\Qoder\2026-11-24\350f7d2e\lifelong-cell`；对目标单独递归实测 **14,442 文件 / 11,216,250,147 B（10.45 GB）**。默认总测 18.83 GB **不含**这 10.45 GB；若简单相加为约 29.28 GB（口径合计，非同一遍历结果）；是否与 `_archive/pre-seed-2026…` 等有硬链接共享**未核**，不要相加当实际磁盘占用。
- 已抢救：`code/proj-ext-test/` 共 21 文件（含 `_SALVAGE_MANIFEST.json`）/ 241,302 B（不含 manifest）。`docs/` 镜像原相对路径；`verify/` 与 `seed/` 保留原名。
- 来源：以上目录/计数为本次 PowerShell 实测；项目状态/读数来自 `README.md`、`FINAL_ARCHITECTURE.md`、`seed/DESIGN.md`、`seed/BASELINE_AUDIT.md`、`verify/theory_certificates.json`。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

1. **恢复知识**：先读 `docs/FINAL_ARCHITECTURE.md`（唯一现行契约）与 `docs/README.md`；忽略被 `_archive` 否定的路线（CRP、HOPE fastmem、局部 Hebbian、prompt 塞记忆、纯生存模拟）。再读 `docs/CAUSAL_CORE.md` 明确「未实现」边界；`docs/seed/BASELINE_AUDIT.md` 供重建时避免 7 类旧偏差。
2. **重建一个最小 SLC**：按 `docs/FINAL_ARCHITECTURE.md §2` 的 77k–100k 参数网络与 §3–§4 的 CE+回放闭环实现；按 §6 预注册 P1–P5，固定测试集 SHA `e102f5c0a3b7e474212a45b2fdb1e51ce7e5606b20d2e6d05b9ff5358187b461`；跑出 test CE 后再宣称；注意 25% 回放 vs 无回放对照（无回放 7.7981 vs 有回放 3.0212）。
3. **重建 LIFE v5 合同**：按 `§10.1–§10.4` 实现 29 维观测/9 动作/24 字节事件/256 事件窗/五流索引/75:25 回放/checkpoint fsync 合同，验收只跑 smoke（30,000 事件/117 更新/116 回放 + 21 测试）；这些代码仅存于 `seed` 接合目标，库内只存 `credit.rs`、`cpc.rs`、`model.rs`、`stream.rs`、`forward.rs` 与 `Cargo.toml`，无法只凭库内文件编译运行。
4. **证书复算**：读 `verify/theory_certificates.json`；每个数值可直接按 JSON 字段重算（如 λ^8=1/256；[2,−3,2] 前缀和 2,−1,1 不保证存活；32P=32000 bits for P=1000）。`theory_checks.js` 已复制但本次未执行。
5. **语料/权重**：`real_world.txt` 1 GB 与 `seed/logs`、`seed/data` 未进库；若要重新训练，回原目录或按 README 的数据协议重生成（未验证生成器可完全复现去重缺陷/切片）。

## 关键代码（自足性要求，SCHEMA §8）

- 真实源码已逐字复制：`code/proj-ext-test/seed/src/credit.rs`（24,836 B，精确 BPTT/资格迹/信用，旧审计指出的核心）、`forward.rs`（22,176 B）、`model.rs`（13,895 B）、`stream.rs`（21,677 B，逐流游标/回放）、`cpc.rs`（9,247 B，CPC-1 可验证原语）、`seed/Cargo.toml`。完整 `bin/slc.rs`（118,187 B）等未复制。
- 关键口径（来自 `FINAL_ARCHITECTURE.md` §10）：

```text
SLC-1: p_θ(x_{t+1} | x_{t-W+1:t}) = g_θ(φ(x_{t-W+1}), …, φ(x_t)), W=16, φ 可学习 256×24 字节嵌入, 输出 256 类 softmax, 损失 CE。
闭环：真实事件 → 当前参数预测 → 真实下一事件 CE 梯度 → 更新参数 → append-only 精确保存 → 回放（当前 checkpoint 之前）→ 逐位续训 → 仅留出收益 > 描述成本时增长。
LIFE v5: 每 tick 29 观测字节；每事件 24 字节记录；每 256 事件结算一次梯度窗；有效回放 0.75·LIFE + 0.25·REPLAY，N_W_start<85 时 1.0·LIFE；回放 clone 不入 exact；checkpoint 是唯一提交清单（fsync 数据 + pending.rename + fsync 父目录）。
预注册门：P1 test CE ≤ 同前缀 bigram − 0.50 bits/byte；P3 学新后退步 ≤ 0.30；P5 未过 P1 禁生长。
```

- 理论证书原值：`code/proj-ext-test/verify/theory_certificates.json`（29 条完整 JSON，本卡只摘 16 条关键项）。

## 坑与教训

- **别把手段/局部指标当能力**：`FINAL_ARCHITECTURE.md:16,225-227`；结构数、loss 下降、测试绿、checkpoint 恢复都只是不变量或工程闭环，不是智能；细胞模型 142 cells/424 edges/2,870 参数 早停 6.93 仍输 unigram 6.18（test）。
- **回放是保持的必要条件**：无回放对照 7.7981 vs 25% 回放 3.0212（`README.md:89-90`）；但回放只是保持手段，不替代机制学习与程序抽象（`CAUSAL_CORE.md:198-201`）。
- **随机反馈 ≠ 真梯度**：`BASELINE_AUDIT.md:27-31` 明确固定随机 B 是反馈对齐近似，不是声明损失的精确梯度；CPU 梯度不清零导致历史梯度重叠加权污染（:21-25）。
- **测量泄漏与数据缺陷**：旧种子训练跳末字节而测量逐字节（:43-47）；checkpoint 不完整（:48-51）；吞吐含 sleep（:53-57）；`real_world.txt` 1 GB 无去重、held-out 落在 4 MiB 尾保留区、头尾偏英文代码（:65-71）；纯生存细胞模拟无文字/指令能力（`FINAL_ARCHITECTURE.md:15`）。这些都是「失败不能归因于数学路线」的反例。
- **算术未会**：SLC-1/2 算术均 0/19，低训练损失只证明记住训练对；已归档 `slc-arithmetic-negative`，不调参续命（`FINAL_ARCHITECTURE.md:148`）。
- **因果不冒充**：纯观测不可识别方向、观察拟合在干预下失效（证书 observational_loss 3 vs causal_loss 0）；完美干预覆盖不满足就只说预测（`CAUSAL_CORE.md:128-142`）。
- **能量/存活证书只是数学例子**：`energy_feasibility`、`hard_survival_constraint`、`pathwise_energy_counterexample` 等来自带能量变量的模拟主体，2026-12-12 已被负责人撤回为「生命之根」（`D:/研究/00-…:24` 与 `66-… §六`）；引用时不得说成主体生命必要条件。
- **接合点陷阱**：`seed` 是 Junction，删除/复制/归档时需显式处理，普通递归计数不含其目标；“总目录 18.83 GB”与“含目标约 28/29 GB”不同口径，勿混报。

## 待办 / 可清理项

- 未实现/未验（`README.md:31-35,110-124`、`FINAL_ARCHITECTURE.md:213-223`）：可塑性维护、MDL 结构生长、scheduled sampling 与自输出回流、语义/状态相似内容寻址推理、24 维感知投影单事件输入、PRETRAIN 连续片段回放、v4 LIFE 自动迁移、视觉/对话/工具行动、多模态适配器；P2/P4 未执行；CPC-1 全未实现且被完全干预覆盖与绑定切分阻塞；SLC/LIFE 能力门 P1 以上的长期/迁移未知。
- 清理建议（仅建议，不执行）：本目录实测 18.83 GB + seed 接合目标 10.45 GB，其中 `_archive/` 17.87 GB 主要是失败尝试的权重/快照，可优先考虑；但本卡 `deletion_readiness: partial`（核心 md + 关键 verify/源码已抢救，`_archive`、logs、data、real_world.txt、方程.txt 未进库，语料与权重不能离线重建）。若用户批删：先把 `方程.txt`、`real_world.txt` 哈希/生成器、`seed/logs` 关键回执搬走，再单独处理 `seed` 接合点（先确认是只删链接还是删除目标，避免误伤 `C:\Users\<user>\Documents\Qoder\...\lifelong-cell` 唯一副本）。
