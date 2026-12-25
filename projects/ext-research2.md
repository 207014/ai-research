---
id: proj-ext-research2
title: "D:\\研究2 — 独立核验分支：CPC-1 闭合与结构化预测记忆 SPM"
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "独立核验/理论闭合分支（实测 260 文件 / 84,069,978 B = 0.08 GB）。CPC-1 四轮全败归档为负证据；唯一核心改为 SPM v1（impl2），验收 6/6 PASS 但读出实为 bigram；审计 INCOMPLETE，v2.72 仅 SAFE-PASS、能力全 NEGATIVE。59 篇 md 与 10 个关键代码已逐字抢救。"
tags: [连续生命, CPC-1, 结构化预测记忆, SPM, 核验, 负结果, 理论闭合, 独立审计]
source_paths:
  - D:/研究2
  - D:/研究2/STATUS.md
  - D:/研究2/FINAL_VERDICT.md
  - D:/研究2/README.md
  - D:/研究2/AUDIT.md
  - D:/研究2/AUDIT_LIFE.md
  - D:/研究2/CORE_DECISION.md
  - D:/研究2/impl2
  - D:/研究2/spec
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 9
  notes: "读全文：README、STATUS、FINAL_VERDICT、AUDIT、AUDIT_LIFE、GOAL_AUDIT、CORE_DECISION、evidence/SPM_VERDICT；读 impl2/spm_core.js 前 120 行；AUDIT.md/GOAL_AUDIT 等互相参照；CLOSURE/THEORY_CLOSURE/DECISION 未读，evidence 220 个原始日志/回执与其余 spec 未逐篇读。"
deletion_readiness: partial
what_would_be_lost: "若现在删 D:\\研究2，会失去未进库的原始证据与实现：(1) evidence/ 220 文件 / 83,812,764 B（占目录 99.7%）中的原始日志、预注册 JSON、five 套 SLC 逐流 checkpoint（slc_content_wake_checkpoints 16、slc_contract_checkpoints 12、slc_evidence_dedup_checkpoints 16、slc_v5_checkpoints 16、slc_v5_pre_overflow_checkpoints 16 个文件）与复核脚本；本卡只记了 STATUS/SPM_VERDICT 的汇总数，未逐一抄录。(2) 未复制的实现：impl/acceptance.js、impl/learner_acceptance.js、impl/life_run.js、impl/life_learner.js 及 _archive/ 4 个失败实现文件（49,601 B，含 life_core_clean_256_1931.js、spm_v2_variable_order_REJECTED 等）。(3) 全部 59 篇 md 已逐字复制进库，但除 STATUS/SPM_VERDICT 等引用条目外未逐篇通读，其语义尚未进本卡正文。"
reproduce: |
  1) 先读 code/proj-ext-research2/docs/README.md、CORE_DECISION.md、evidence/SPM_VERDICT.md，确定唯一核心口径：impl2/ StructuredPredictiveMemory，而非已归档的 impl/ CPC-1。
  2) 运行 SPM 验收：需 Node.js（项目禁 Python）；把 code/proj-ext-research2/impl2/{spm_core.js,acceptance.js} 放入同一目录，执行 `node acceptance.js`。预期 6/6 PASS：V1 CE 5.545→3.204、V2 退化 −0.043≤0.3、V3 checkpoint 100 字节逐位一致、V4 如实报无增长、V5 无 trace.slice(-maxK)、V6 无因果/生命声称。边界：V1 的大幅下降只证明学到 bigram 关联，不证明无限上下文/组合/因果。
  3) 复算更新律：核心为 `M←αM+η(e_y−p)qᵀ`，α=1.0、η=0.15（资源参数，非算法定值）；对字节流 prevByte∈[0,255] 做 256×256 读出。其余能力门（G2 组合、G7 远端依赖、真实语义 A/B）未过，当前无复现路径。
  4) 原始 evidence 日志与 checkpoint 未进库；要复核 v2.22–v2.72 的每个读数，只能回原目录或按 spec/13、spec/14 与 STATUS.md 的重跑描述重新构造（本卡未复制运行脚本与数据）。
references:
  - "D:/研究/03-统一预测记忆-数学规格-v1.0.md §10.6:4336-4383（经代码注释与 README 引用）"
  - "D:/研究/03-统一预测记忆-数学规格-v1.0.md §9.11:4025-4043（CE 秩一写律 M←αM+η(e_y−p)qᵀ）"
  - "D:/研究/03-统一预测记忆-数学规格-v1.0.md §10.2:4163-4176（内容寻址回忆）"
  - "D:/研究/03-统一预测记忆-数学规格-v1.0.md §10.10:4550-4554（载荷码 L(v)=db）"
  - "D:/研究/03-统一预测记忆-数学规格-v1.0.md §10.11:4562-4595（锚定低秩凸读出）"
  - "D:/试验/CAUSAL_CORE.md（CPC-1 五缺口闭审来源）"
  - "C:/Users/<user>/.qoder/memory/user-general-intelligence-researcher-profile.md:14（学习是唯一目标）"
salvaged_code:
  - "code/proj-ext-research2/docs/AUDIT_LIFE.md"
  - "code/proj-ext-research2/docs/AUDIT.md"
  - "code/proj-ext-research2/docs/CLOSURE.md"
  - "code/proj-ext-research2/docs/CORE_DECISION.md"
  - "code/proj-ext-research2/docs/DECISION.md"
  - "code/proj-ext-research2/docs/FINAL_VERDICT.md"
  - "code/proj-ext-research2/docs/GOAL_AUDIT.md"
  - "code/proj-ext-research2/docs/IMPLEMENT_PLAN.md"
  - "code/proj-ext-research2/docs/NEXT_RESEARCH_TARGET.md"
  - "code/proj-ext-research2/docs/README.md"
  - "code/proj-ext-research2/docs/STATUS.md"
  - "code/proj-ext-research2/docs/THEORY_CLOSURE.md"
  - "code/proj-ext-research2/docs/evidence/A1_ROOT_CAUSE.md"
  - "code/proj-ext-research2/docs/evidence/C2_NIAH_CORRECTED.md"
  - "code/proj-ext-research2/docs/evidence/composition_error_analysis_review.md"
  - "code/proj-ext-research2/docs/evidence/composition_statistics_review.md"
  - "code/proj-ext-research2/docs/evidence/CONTINUITY_PROTOCOL.md"
  - "code/proj-ext-research2/docs/evidence/diag_bilinear_breakthrough.md"
  - "code/proj-ext-research2/docs/evidence/diag_bilinear_v1_failure.md"
  - "code/proj-ext-research2/docs/evidence/diag_binding_escape.md"
  - "code/proj-ext-research2/docs/evidence/diag_codebook.md"
  - "code/proj-ext-research2/docs/evidence/diag_combination_root.md"
  - "code/proj-ext-research2/docs/evidence/diag_continuity_falsification.md"
  - "code/proj-ext-research2/docs/evidence/diag_gapspread_invalid.md"
  - "code/proj-ext-research2/docs/evidence/diag_learner_real_corpus_failure.md"
  - "code/proj-ext-research2/docs/evidence/diag_niah_fair_gap.md"
  - "code/proj-ext-research2/docs/evidence/diag_prerequisite_unclosed.md"
  - "code/proj-ext-research2/docs/evidence/diag_readout_theory_error.md"
  - "code/proj-ext-research2/docs/evidence/diag_recall_implementation_failure.md"
  - "code/proj-ext-research2/docs/evidence/diag_research_final_convergence.md"
  - "code/proj-ext-research2/docs/evidence/diag_sparsity.md"
  - "code/proj-ext-research2/docs/evidence/EXTERNAL_AUDIT_G1_G10.md"
  - "code/proj-ext-research2/docs/evidence/grammar_growth_gate_review.md"
  - "code/proj-ext-research2/docs/evidence/grammar_identifiability_review.md"
  - "code/proj-ext-research2/docs/evidence/IMPL_REVIEW_CHECKLIST.md"
  - "code/proj-ext-research2/docs/evidence/latent_program_induction_review.md"
  - "code/proj-ext-research2/docs/evidence/program_composition_review.md"
  - "code/proj-ext-research2/docs/evidence/R1_REMOTE_REVIEW_CHECKLIST.md"
  - "code/proj-ext-research2/docs/evidence/REVIEW_CHECKLIST.md"
  - "code/proj-ext-research2/docs/evidence/schema_macro_induction_review.md"
  - "code/proj-ext-research2/docs/evidence/spec14_integrated_review.md"
  - "code/proj-ext-research2/docs/evidence/SPM_REVIEW_CHECKLIST.md"
  - "code/proj-ext-research2/docs/evidence/SPM_VERDICT.md"
  - "code/proj-ext-research2/docs/evidence/V2_REVIEW_CHECKLIST.md"
  - "code/proj-ext-research2/docs/spec/01-高维交互表示.md"
  - "code/proj-ext-research2/docs/spec/02-绑定自组织.md"
  - "code/proj-ext-research2/docs/spec/03-因果方向判据.md"
  - "code/proj-ext-research2/docs/spec/04-MDL可算性与稀疏路由.md"
  - "code/proj-ext-research2/docs/spec/05-对齐研究规格.md"
  - "code/proj-ext-research2/docs/spec/06-资源合同维度.md"
  - "code/proj-ext-research2/docs/spec/07-结构选择协议对齐.md"
  - "code/proj-ext-research2/docs/spec/08-内容寻址回忆闭合.md"
  - "code/proj-ext-research2/docs/spec/09-可学习绑定理论闭合.md"
  - "code/proj-ext-research2/docs/spec/10-P1检验更正.md"
  - "code/proj-ext-research2/docs/spec/10-P1真实target检验.md"
  - "code/proj-ext-research2/docs/spec/11-P1锚秩检验成立.md"
  - "code/proj-ext-research2/docs/spec/12-可变阶上下文读出升级.md"
  - "code/proj-ext-research2/docs/spec/13-递归连续状态闭合.md"
  - "code/proj-ext-research2/docs/spec/14-语义候选生成最小任务.md"
  - "code/proj-ext-research2/impl2/spm_core.js"
  - "code/proj-ext-research2/impl2/acceptance.js"
  - "code/proj-ext-research2/impl/cpc1_core.js"
  - "code/proj-ext-research2/impl/life_core.js"
  - "code/proj-ext-research2/impl/life_acceptance.js"
  - "code/proj-ext-research2/evidence/verify_nary_interaction.js"
  - "code/proj-ext-research2/evidence/verify_binding_emergence.js"
  - "code/proj-ext-research2/evidence/verify_causal_direction.js"
  - "code/proj-ext-research2/evidence/verify_mdl_and_routing.js"
  - "code/proj-ext-research2/evidence/verify_unseen_combination.js"
---

## 是什么

`D:\研究2` 是 2026-11-27 起的**独立核验/理论闭合与实现分支**：由主代理统筹五个子代理各写一章规格，核验「CPC-1」五项缺口并做最小实现与预注册验收；同日主会话审计后决定**唯一核心改为结构化预测记忆 SPM v1（`impl2/`）**，把 CPC-1 factor graph（`impl/`）归档为负证据、不再维护（`README.md:7-9`、`CORE_DECISION.md:19-25`）。目录顶层 12 个 md + `spec/`（15 篇）+ `evidence/`（220 文件，含 32 篇 md、20 个 js、日志与 5 套 checkpoint）+ `impl/`（CPC-1 失败实现）、`impl2/`（SPM 唯一核心）、`_archive/`（4 个失败/被拒实现）。

`STATUS.md:3` 自报：**更新 2026-11-28，主规格 v2.72 / README v3.71 / 证据 #262；完成度审计 INCOMPLETE**；当前目标未完成。顶层 mtime 2026-11-28 22:27。

## ★ 原理（它为什么这么做 / 机制是什么）

### 1. CPC-1 理论闭合（A 路线，后归档为负证据）

- 唯一状态：动态同构图 `S_t=(V_t,E_t,Λ_t)`，`V_t` 同质连续节点（初始一个无语义向量）、`E_t⊆V_t×V_t` 同质有向边（初始空）、`Λ_t` 节点/边参数；精确经历是只追加 trace，不是独立记忆模块（`CAUSAL_CORE.md:43-63`）。
- 统一更新律 `S_{t+1}=U_θ(S_t,O_t,A_t,G_t,H_t)` 内部分六子步（绑定、关系、转移、读出、结构事务、追加 trace），不得拆成独立学习系统/奖励模型/记忆代理（`CAUSAL_CORE.md:65-82`）。
- 单一生成模型：编码 `q_φ(S_t|O≤t,A<t,G_t,H_t)`、因果转移 `p_θ(S_{t+1}|S_t,A_t)`、观测解码 `p_θ(O_t|S_t)`、目标条件策略 `Q_θ(S_t,G_t,a)=E[r_θ(S_{t+1},G_t)]`、程序即子图（`CAUSAL_CORE.md:84-127`）。
- 因果可识别性七前提：无未测混杂、do 一致性、正性、时序因果、马尔可夫性、忠实性、机制不变性；**完美干预覆盖**（对每个潜在因果因子存在独立 do 动作且组合正概率）是硬前提；纯观测只能识别到马尔可夫等价类，覆盖不到只能报预测、不得声称因果理解（`CAUSAL_CORE.md:128-142`；`D:/研究2/README.md:25-27` 引用 `CAUSAL_CORE.md:140-142`）。当前 LIFE v4/v5 无完全干预覆盖。
- 二部分 MDL 结构事务：`L(D)=L(k)+L(θ|k)+L(D|k,θ)`；结构码 Elias gamma、float32 参数按 32P bit 计、验证块四块各 1024 事件、候选间隔 4096、每次最多 32 候选、程序子图最大长度 4；四块总码长严格下降才提交，否则回滚（`CAUSAL_CORE.md:144-180`）。权重 v1：β=1, λ=1, λ_p=1（`CAUSAL_CORE.md:182-194`）。预注册验收裕量：未见组合 NLL 低 ≥0.10 bits/event 且 exact 高 ≥10 个百分点；未见干预低 ≥0.10；同构迁移少 2 倍经历；旧任务退化 ≤0.05 bits/event（`CAUSAL_CORE.md:217-222`）。
- 13 节闭审补齐：n 元交互须由角色位因子节点 + n 条参数边表示（XOR3 三阶 Möbius 系数 4）；绑定首次用 trace 时间/字节位置键，重复统计后漂移为内容单元；MDL 32P；top-k 只在激活集重归一化是近似；六项规格对齐条件（`CAUSAL_CORE.md:287-305`）。

### 2. 为什么 A 路线被否（四轮全失败 + 一次测量泄漏）

- **A1 文本门 FAIL**：修正前 3 个真 bug（valBlock 拍成 256 而非冻结 1024、参数码按表条目膨胀而非 P=d+2^k、层权重用累计 nll 下溢）修复后 A1 从 7.715→5.181，仍高于 bigram 4.966 与门 4.466；MDL 只接纳 k=1（47 次高阶候选被拒），退化为 bigram+unigram 混合（`AUDIT_LIFE.md:30-47`）。随后独立外部审计发现原 A1/A3 尺子有「测试目标回写模型」的测量泄漏判 INVALID；修尺后 A1 仍 FAIL（**5.594** > bigram 4.966，门 4.466），G1–G10 联合 REJECT（`GOAL_AUDIT.md:14-16, 30-33`、`docs/evidence/EXTERNAL_AUDIT_G1_G10.md`）。
- **A7 未见组合 FAIL**：XOR 规则预测错（`p_true=0.1578 < p_max=0.2100`），触发 `CAUSAL_CORE.md:278` 停止条件；根因同源——MDL 门只接纳 k=1，装不下三元交互（`AUDIT_LIFE.md:15-21`）。
- **C2 长程依赖假 PASS**：主体用 `trace.slice(-maxK)` 只看最近字节；20000 字节前信号不影响预测；旧 gap 判据的 gap 恒为分母效应（`FINAL_VERDICT.md:49-59`、`GOAL_AUDIT.md:17`）。
- **三条修复路线实测走不通**：①字节级 k≥2 MDL 判据 FAIL（256² 稀疏、码本单位错配、字节级码本 1486–1801 b > 原 32P 码 896 b；`spec/07` 已回退）；②内容寻址回忆双重失败（20000²×3＝12 亿次点积卡死；单字节确定性哈希当 K_θ 使同字节 key 全同，退化为按字节分组计数）；③可学双线性绑定 `W(s⊗r)+As+Br` 在受控 XOR3 探针 PASS（p=0.691），真实语料发散（20K CE 5.112、200K CE 5.372，bigram 4.864/4.531）；根因是实现同时学 E/W/B 全参数，违反「U/W 锚定冻结 + 只学凸头 A_z/b_z」（`GOAL_AUDIT.md:19-25`、`FINAL_VERDICT.md:61-81`）。再深一层：研究规格自己承认锚定/一般 CE/真实关系未闭合，四个验证器只验人工构造矩阵的数学性质，不是真实语料学习器（`FINAL_VERDICT.md:76-81`）。**A 的四条失败路线统一为「抄了机制外形、跳过规格前提」，不把 FAIL 包装成 PASS、不调参续命。**

### 3. 唯一核心 SPM v1（B 路线）

`CORE_DECISION.md:8-25` 选择 `D:\研究` v3.00 §10.6 的**结构化预测记忆**：一个联合自由能 + 一个后验更新 + 一个读出 + 一个 MDL 成本；矩阵快记忆＝空栈连续载荷特例，内含连续载荷跨时间状态；WVPT 栈与锚定低秩凸读出是可选扩展。为什么选 B：A 无跨全历史连续状态、4 轮全负；B 有统一理论与 4 个 PASS 验证器（研究自己明说只证机制自洽、端到端能力未证）。

- 唯一状态 `state={q,γ,v}`：`q` 控制状态（−1=BOS，0..255=上一字节）；`γ=[]` 栈（空栈特例）；`v` 是 `Float64Array(256*256)` 连续载荷矩阵 M，初始全零（`impl2/spm_core.js:42-68`）。
- 读出：`p(e|v_t,q_t)=softmax(v[prevByte,:])`，无任何 `trace.slice(-maxK)` 窗口；无学习评估 `evaluateWithoutLearning` 不回写 v/q/γ/外存（`impl2/spm_core.js:24-98`）。
- 更新：CE 下一事件损失的解析秩一梯度 `M←αM+η(e_y−p)qᵀ`，实现取 `α=1.0`、`η=0.15`（资源参数）；载荷码 `L(v)=d·b, b=ceil(log2(R/ε))`，代码 `PARAM_BITS=10`（R=10, ε=0.01），自由能 `F=NLL+τ KL+β_m Ω(C)+β_a c`，空栈点质量使增量 KL=0、无决策前动作使 c=0（`impl2/spm_core.js:24-25,49-55,100-120`；`SPM_VERDICT.md:21-25`）。
- 已知边界：**读出只用单字节 prev 查 v 的一行，本质是 bigram 关联矩阵**；V1 的大幅 CE 下降是真实学到高频 bigram 统计，不是长程/组合理解；WVPT 栈、锚定低秩凸读出、TopK 内容寻址均未实现（`SPM_VERDICT.md:28-40`）。

### 4. 后续理论推进（STATUS 11-28，v2.57–v2.72）与统一负结论

- 递归连续状态 `h_t=0.999h_{t−1}+0.001·embed(x_t)+256×32低秩载荷`：64 步跨 target 排序 4/4 PASS、最小 margin 0.006348296538；旧 gapSpread 判据被证 INVALID；但 full R1 未建立（exactRecall=null，readout Top-4 own 0/4，rank 18/7/18/18，未做 20000 步）；SNR 界：α=0.999、lag=20000 注入贡献 2.04e-12、SNR≤9.12e-11（`STATUS.md:30-37`）。
- 语义候选两门（spec/14，仅合成可识别子类）：A recall/precision 0.945；B coverage 0.8994/min 0.874/singleton 0.926；NLL gain 0.151716705、MDL gain 0.051903511，5/5 正（`STATUS.md:39-48`）。
- 查询级潜在程序归纳（v2.22）：原子恢复 1.0、collapse 0；train query NLL/MDL gain 580.180653；online gain vs direct 0.125408906 / vs adaptive 0.059227455（5/5）；Bayes gap 0.000845649（`STATUS.md:50-57`）。
- 固定 DSL 条件组合（v2.23–2.30）：Composition **FAIL**（seed11 A=0.916667、seed23/73 B=0.938889 < 预注册每种子 0.94；pooled micro B 1143/1200=0.9525，诊断为小样本/5% 注入噪声，非组合执行缺陷证据）；后续「潜在原子程序 + 未见非交换有序组合」（v2.30）PASS：原子恢复 1.0、律选择 5/5、未见组合 .947 对 direct .2664（`STATUS.md:59-70,110-117`）。
- 外部 LIFE v5 逐流游标（v2.72 前）：1,000 tick＝30,000 精确事件/117 更新/116 World 回放/1 次 warmup；fingerprint `482a3347e9894b73ac80cfbe0cf9af931c1ab7a484c4d928f2785886738c0d7b`、checkpoint SHA `e9095a820ec235f4e9bc24f65a121c8f46514db119eda1c8ccf3d5a4f8242023`；只证逐流记账/崩溃恢复/断点续训，不证内容寻址推理记忆、旧任务保持、结构生长、长期可塑性（`STATUS.md:119-125`；`D:/试验/FINAL_ARCHITECTURE.md:207,209`）。
- **最终判定（STATUS v2.72）**：连续闭环已接入 `[0,20]` 有界损失双边 `2nε` 诊断、成本证书、Lifshitz 维护界等；六窗 SAFE-PASS 但**维护 0 / 改善 0**、能力诊断 **NEGATIVE**；v2.72 显式任务键路由六窗数学/区间门通过但能力全 NEGATIVE：通用智能 test −5.3947/−6.6971/−13.0866、Bayes −4.4031/−2.3912/−4.7358，朴素结构码 2898.61–3726.48 nats；**r8 INVALID、r16 曾有效控制 REJECT、r22 权威 PASS/ACCEPT 仅限有限 WVPT 条件类（128 候选/16 stack-ready，五种子 P1–P9 与 G1–G10 全过）**；目标完成度 **INCOMPLETE**；不调键/降精度/扩库续命（`STATUS.md:3-5`、`README.md:7-11`）。

## ★ 怎么实现（方法、命令、参数、阈值）

- **语言/环境**：Node.js；项目规则禁 Python（`CORE_DECISION.md:30`、`README.md:40` 说明证据为 Node.js 脚本）。无外部模型/无第二智能中心。
- **SPM 验收**：`node impl2/acceptance.js`（主代理实跑 6/6 PASS，EXIT=0）；冻结判据 V1–V6 见 `SPM_VERDICT.md:6-17` 与 `impl2/acceptance.js`。
- **SPM 参数**：`VOCAB=256`、`PARAM_BITS=10`、`alpha=1.0`、`eta=0.15`、`tau=0.1`、`beta_m=1e-9`、`beta_a=0`；RNG 初始 `0x9e3779b9`（`impl2/spm_core.js:24-25,49-67`）。
- **CPC-1 原语（Rust `seed/src/cpc.rs`，对应旧 `D:/试验` 版本）**：Möbius 变换/重建、Elias gamma 与 32P 码长、top-k 稀疏路由、严格码长下降绑定门；6 项单测通过（`CAUSAL_CORE.md:297-304`）；注意这是 D:/试验 seed 的 Rust 原语，不是 D:/研究2 Node 实现。研究2 的四个 JS 验证器：`verify_nary_interaction.js`（7 PASS/0 FAIL）、`verify_binding_emergence.js`（shared 42.7b<128b commit=true；locked 151.9b>128b commit=false；segments=0 暴露切分未演示）、`verify_causal_direction.js`（do(A) gap=0.5、do(Y) gap=0；MEC_insufficient=true）、`verify_mdl_and_routing.js`（ALL PASS；32000 bits；K=8、k=2 激活 [1,2]）（`AUDIT.md:22-27`）。
- **SPM 核心伪码**（依 `impl2/spm_core.js:73-120`，非新增实现）：

```js
// 状态：v = Float64Array(256*256)，未见 maxK 窗口
readout(prevByte) {                       // 不写状态
  if (prevByte < 0) return uniform(256);  // BOS 均匀先验
  return softmax(v.subarray(prevByte*256, prevByte*256+256));
}
learn(prevByte, y) {                      // CE 秩一更新（α=1.0, η=0.15）
  const p = readout(prevByte);
  for (let j = 0; j < 256; j++) v[prevByte*256 + j] =
      alpha * v[prevByte*256 + j] + eta * ((j===y?1:0) - p[j]) * 1;
  // q 取上一字节标量；空栈 γ=[]；非零参数计数用于 L(v)=nonzero*10 bit
}
freeEnergy(nll) { return nll + tau*0 + beta_m*nonzero*10*Math.LN2 + beta_a*0; }
```

- **STATUS 中证书口径**：v2.63 证 `none` 是当前模型类精确后验、同历史维护期望收益为 0；v2.66 任务混合增益 ≥ΣqKL(p_z||p0)−H(q)，硬键另扣 (1−ε)κ0+εDmax；v2.71 给 Pinsker 2ΣTV² 下界与回本事件数 `n>(Ω+βC)/(2δ²)`（`STATUS.md:3,5`）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 理论源头：`D:\研究` v3.00 §10.6 结构化预测记忆（`README.md:7-9`、`CORE_DECISION.md:10-16`）；SPM 代码注释列 `D:/研究/03-统一预测记忆-数学规格-v1.0.md` 的 §10.6:4336-4383、§9.11:4025-4043、§10.10:4550-4554、§10.2:4163-4176、§10.11:4562-4595（`impl2/spm_core.js:8-15`）。
- 目标/方法论来源：`D:/试验/CAUSAL_CORE.md`（CPC-1 五缺口与停止条件）；`C:/Users/<user>/.qoder/memory/user-general-intelligence-researcher-profile.md:14`（学习本身是唯一目标）；owner 原话「六窗」「不调参续命」等见 `README.md:15-30`。
- 未见外部论文/上游仓库引用在已读段落中的记录；`spec/` 其余各篇的引用未逐篇核对，不在此编造。

## ★ 完成了什么（状态 + 可复算读数）

| 项 | 结果 | 出处 |
|---|---|---|
| CPC-1 理论闭合 | spec/01–07 五缺口补齐；5/5 逐章核验；四验证器实跑退出 0；但明确不声称因果理解（完全干预覆盖不满足） | `AUDIT.md:20-45`、`CLOSURE.md`、`THEORY_CLOSURE.md` |
| CPC-1 A1 文本门 | FAIL：旧尺 5.180929 vs bigram 4.965922（门 4.465922）；修测量泄漏后 5.594 > 4.966；早期自审旧尺 INVALID | `AUDIT_LIFE.md:30-47`、`GOAL_AUDIT.md:15,30-33` |
| CPC-1 A2–A6 | A2 PASS（仅 1 次 MDL 提交 layers=[0,1]，47 拒）、A3 PASS 0.052467≤0.3、A4 PASS 100 字节一致、A5 PASS trace 200000 单调无未来样本、A6 PASS 无 do 接口 | `FINAL_VERDICT.md:19-27`、`AUDIT_LIFE.md:32-39` |
| CPC-1 A7 未见组合 | FAIL：XOR 规则 p_true 0.1578 < p_max 0.2100，触发停止条件 | `AUDIT_LIFE.md:15-21` |
| 内容寻址回忆 | 双重失败：O(N²) 卡死（20000²×3=12 亿点积）；单字节哈希退化为按字节分组计数；已归档 `_archive/` | `FINAL_VERDICT.md:49-59`、`GOAL_AUDIT.md:24` |
| 可学双线性绑定 | 人工 XOR3 探针 PASS p=0.691；真实语料 20K CE 5.112、200K CE 5.372（bigram 4.864/4.531）发散；根因同时学全参数违反锚定冻结 | `FINAL_VERDICT.md:61-74`、`GOAL_AUDIT.md:25` |
| SPM v1 验收 | **6/6 PASS**：V1 CE 5.545→3.204；V2 退化 −0.043；V3 checkpoint 逐位一致；V4 如实报无增长；V5 无 maxK；V6 无因果声称。边界：空栈连续载荷特例、读出=bigram、G7 未过 | `SPM_VERDICT.md:4-40`、`STATUS.md:24-28` |
| 递归状态 | 64 步跨 target 排序 4/4 PASS，margin 0.006348296538；full R1 未建立；SNR lag=20000=2.04e-12，≤9.12e-11 | `STATUS.md:30-37` |
| 语义候选 A/B | 合成子类：A recall/precision 0.945；B coverage 0.8994（min 0.874/singleton 0.926）；NLL gain .151716705、MDL gain .051903511，5/5 正 | `STATUS.md:39-48` |
| 潜在程序归纳 | 恢复 1.0、collapse 0；NLL/MDL gain 580.180653；online gain .125408906/.059227455；Bayes gap .000845649（合成） | `STATUS.md:50-57` |
| DSL 条件组合/后续 | 预注册每种子 .94 FAIL（seed11 A .916667，seed23/73 B .938889）；后 v2.30 固定有限 DSL 非交换组合 PASS .947 对 direct .2664，不能外推真实组合 | `STATUS.md:59-70,110-117` |
| LIFE v5 逐流游标 | 1000 tick=30,000 事件/117 更新/116 回放；fingerprint 482a3347…、checkpoint e9095a82…；只证记账/恢复/续训 | `STATUS.md:119-125` |
| 最终状态（2026-11-28） | 审计 INCOMPLETE；六窗只 SAFE-PASS、维护 0/改善 0；v2.72 能力全 NEGATIVE（见上）；r8 INVALID/r16 REJECT/r22 PASS 仅有限 WVPT 类 | `STATUS.md:3-5`、`README.md:7-11` |

**本卡抢救产物（2026-12-18 实测）**：全部 59 篇 md（247,235 B）+ 10 个关键 JS 代码 → `code/proj-ext-research2/` 共 **69 文件 / 309,412 B（另加 manifest）**；逐文件 SHA-256 与原件一致 0 mismatch（`_SALVAGE_MANIFEST.json`）。

## 到哪一步（事实层）

- 2026-12-18 实测：`D:\研究2` **260 文件 / 10 目录 / 84,069,978 B（0.08 GB）**；顶层 mtime 2026-11-28 22:27。
- 子目录：`evidence/` 220 文件 / 83,812,764 B；`spec/` 15 文件 / 66,164 B；`_archive/` 4 / 49,601 B；`impl/` 7 / 42,723 B；`impl2/` 2 / 19,168 B；根目录 12 md（STATUS 17,029 B、README 9,391 B、FINAL_VERDICT 9,439 B、AUDIT_LIFE 5,637 B、AUDIT 4,123 B 等）。
- 已抢救到 `code/proj-ext-research2/`：69 文件 / 309,412 B（md 59 / 247,235 B + js 10）。`docs/` 下镜像原相对路径（`spec/…`、`evidence/…`）；`impl2/`、`impl/`、`evidence/verify_*.js` 保留原子路径。未复制 evidence 日志/json/checkpoint、剩余 impl js、`_archive/`。
- 来源：`STATUS.md`、`README.md`、`FINAL_VERDICT.md`、`AUDIT*.md`、`CORE_DECISION.md`、`impl2/spm_core.js` 及目录实测。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

1. **只读结论**：`docs/README.md` → `docs/CORE_DECISION.md` → `docs/evidence/SPM_VERDICT.md` → `docs/STATUS.md` §三（所有以后能力读数与最终判决）；要复核 A 路线失败根因读 `docs/AUDIT_LIFE.md`、`docs/GOAL_AUDIT.md`、`docs/FINAL_VERDICT.md`。
2. **复跑 SPM**：Node.js 环境，将 `impl2/spm_core.js` 与 `impl2/acceptance.js` 同目录执行 `node acceptance.js`；依赖仅 Node 内置模块（实际未在本机重跑——本卡未运行，仅照原文记录 6/6 PASS）。预期边界：V1 学到的是 bigram 统计；不要将 PASS 当无限上下文/组合能力。
3. **复现某条后续结论**：按 `docs/spec/13-…md`、`spec/14-…md` 与 `STATUS.md` 对应版本的源码 SHA/预注册 SHA 找原件；本库只保留了 md 与 5 个 verification js，原始 `evidence/*.log` 与 `.json` 未复制，因此无法离线按 SHA 复核。
4. **重新拿回未复制部分**：回原目录 `D:\研究2\evidence`、`impl`、`_archive` 拷取；若原目录已删，仅能按 `docs/` 内的公式与预注册判据重写实现，不保证复现原随机数与 checkpoint。

## 关键代码（自足性要求，SCHEMA §8）

- SPM 核心实现在 `code/proj-ext-research2/impl2/spm_core.js`（9,585 B，267 行）与验收 `impl2/acceptance.js`（9,583 B）。关键不变量（`spm_core.js:42-120, 130-267`）：
  - 唯一状态 `{q,gamma,v}`、`v` 为 65536 个 float64；
  - 读出只读 v 的一行（prevByte 索引）；
  - 更新 `M ← αM + η(e_y − p)qᵀ`；`ωBits = nonzero * 10`；
  - 评估 `evaluateWithoutLearning(bytes, prevByte=-1)` 逐字节累计 NLL 且绝不回写状态；
  - 文件头明示「栈扩展未实现，空栈特例；无 do/反事实，不声称因果理解/生命/通用智能」。
- CPC-1 理论见 `docs/spec/01–07` 与 `docs/evidence/verify_*.js`；失败的 `impl/cpc1_core.js`、`impl/life_core.js`、`impl/life_acceptance.js` 已逐字复制为负证据。
- 验收读数原文见 `docs/evidence/SPM_VERDICT.md:6-17`；状态表见 `docs/STATUS.md:3-5`。原始 receipt 文件（`evidence/slc_*.log` 等）未在库内，本卡不内联其全文。

```js
// 由 impl2/spm_core.js:49-120 提炼（复算口径，不是第二实现）
alpha = 1.0; eta = 0.15; VOCAB = 256; PARAM_BITS = 10;
p = softmax(v[prevByte*VOCAB .. prevByte*VOCAB+VOCAB-1]);   // 或 BOS 均匀
for (j=0..255) v[prevByte*VOCAB+j] =
    alpha * v[prevByte*VOCAB+j] + eta * ((e_y[j]) - p[j]);
// 自由能 F = NLL + tau*KL + beta_m*(nonzero*10)*ln2 + beta_a*c
// 空栈/单控状态 ⇒ 增量 KL=0；纯预测无动作 ⇒ c=0
```

## 坑与教训

- **测试绿/PASS ≠ 能力**：SPM V1–V6 全过仍只是 bigram；CPC-1 A2–A6 五项 PASS 但核心 A1/A7 双 FAIL，且旧尺子还出现「测试目标回写模型」的测量泄漏（`GOAL_AUDIT.md:30-31`）。共识：先修尺子、再读能力。
- **机制自洽 ≠ 真实语料有效**：四个研究验证器用人工矩阵/人工构造；可学绑定在 XOR3 探针 PASS、真实语料 20K→200K CE 反升；统一解释是跳过锚定冻结/SVD 恢复/冻结管线前提（`FINAL_VERDICT.md:61-81`）。
- **判据本身会错，负结论要用正确尺子**：gapSpread 判据被证无关 target（INVALID）；NIAH「256 字母表是根因」被否（V=32 只到 5/64 且引 NaN）；「固定 R1 不成立」等负结论曾基于错 target 被撤回。否定同样须标尺正确（`FINAL_VERDICT.md:82`、`STATUS.md:30-37`）。
- **每种子门不能拿均值顶**：DSL 组合 seed11 A=.9167 等未过每种子 .94，尽管 pooled .9525、NLL/MDL 5/5 正；不调阈值、不改判据，如实判 FAIL（`STATUS.md:59-70`）。
- **区分机制/能力/INVALID**：v2.22–2.30 在固定有限合成类上 PASS 不能外推真实语义/开放组合/G7；LIFE v5 恢复 smoke 不是持续学习；v2.72 任务键六窗数学门通过但能力全 NEGATIVE；r8 INVALID、r16 REJECT、r22 仅有限 WVPT PASS（`STATUS.md:127-135`）。
- **不并列养两套、不扩 maxK 续命**：A 四轮失败后决策唯一核心 B，`impl/` 归档负证据、不双轨（`CORE_DECISION.md:17-25`、`README.md:9`）。

## 待办 / 可清理项

- 未达标（`STATUS.md:127-135`、`README.md:11`）：目标 INCOMPLETE；G2 组合、G7 远端依赖（需独立候选检索 + 20000 步 R1）、真实语义 A/B、开放组合、真实内部持续学习、通用计算 Pareto、最坏无限上下文均未过；本轮不再造第 N 个实现变体，先闭理论/判据。
- 本卡只复制了 md + 10 个关键 JS；若要「完整可复核」需补搬 evidence 原始日志/预注册 json/5 套 checkpoint 与剩余 impl js（合计约 84 MB 减去已复制 0.3 MB）。
- 清理建议：`D:\研究2` 仅 0.08 GB，体量小、作为独立核验负证据价值高，**不建议优先清理**；若用户要删，先补搬 `evidence/`（220 文件/83.8 MB）与 `_archive/` 四个被拒实现；当前 `deletion_readiness: partial`。
