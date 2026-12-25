# 任务状态快照（供上下文压缩后恢复）

> 更新：2026-11-28（主规格 v2.72 / README v3.71 / 证据 #262；完成度审计 INCOMPLETE，动作公式已复跑，内部巩固上限/2ε因果门已证并工具核验；顺序自适应Freedman＋总漂移Γ＋β_aC_a证书已补并接入连续闭环，有限机制紧Γ已工具核验，开放流未见机制不可因果认证已证，fixed-share维护tracking累计界已证并有限穷举，连续时间五策略混合六窗A1–A5全PASS但能力诊断NEGATIVE，精确共轭基线定理证明none精确模型类内维护无期望收益，结构细化信息增益判据要求先证I(F;Z|S)>近似KL+Ω+βC，任务/程序键定理给出JS散度正互信息与在线误键成本门，任务混合端到端定理给出ΣqKL−H(q)净收益门与有界LLR误键率，TemporalModel任务混合的类别KL/Student-t时间KL/熵/码长/复杂度已闭式化，Student-t交叉期望J有严格区间包络，v2.69潜在任务验证器实现因副本同观全事件而INVALID归档；v2.70改为可观测任务键路由（上一提交一级路径桶/最多8键/每任务只观察路由事件），门退化为ΣKL(p_z||p0)>Ω+βC，v2.71给Pinsker 2ΣTV²下界与回本事件数；v2.72显式任务键真实流六窗数学/区间门通过但能力全NEGATIVE，朴素结构码吞掉KL增益且test全退化；r8 总体 INVALID，r16 曾 REJECT，r22 权威 PASS/ACCEPT，五种子 P1–P9 与 G1–G10 全过）
> 当前目标：D:\研究2 实现连续存在、随经历学习并保持/组合旧能力的智能主体（active goal 1795776728439-3816d2；目标未完成）
> **最新理论同步：主规格 v2.72 / README v3.71 / 证据 #262。唯一核心为 B（D:\研究 §10.6 结构化预测记忆），A（CPC-1 factor graph）归档负证据。完成度审计 INCOMPLETE；动作公式已复跑，内部巩固上限与2ε因果门已证并工具核验；连续闭环接入 [0,20] 有界2nε项后两仓库六窗仍只SAFE-PASS、维护0/改善0；v2.57补顺序Freedman＋总漂移Γ＋β_a C_a证书，v2.58连续闭环已接入确定性成本与通用Γ，v2.59有限机制紧Γ已工具核验，v2.60开放流未见机制不可因果认证已证，v2.61 fixed-share完整因果维护策略的纯预测/成本加权累计tracking界已证并729路径穷举；v2.62专用连续时间五策略混合已跑真实流六窗，A1–A5数学/因果门全PASS但能力诊断NEGATIVE；v2.63证明none是当前模型类精确后验、同历史维护期望收益为0，故#252追溯为探索性失配诊断；v2.64补结构细化信息增益判据；v2.65任务/程序键定理证明类别增益为JS散度；v2.66任务混合端到端定理证明精确混合增益≥ΣqKL(p_z||p0)−H(q)，硬键再扣(1−ε)κ0+εDmax，并有界LLR误键率界；v2.67把TemporalModel任务混合的类别KL、Student-t时间KL、熵、定点码长、O(K)计算/O(KV²)内存闭式化，v2.68给一般时间KL积分J的严格区间包络，理论证书项闭合；v2.69证书验证器首跑INVALID（所有任务副本同观全事件而保持相同）；v2.70改为可观测任务键路由：上一Git提交一级路径桶，训练前缀冻结最多8键+other，每任务只观察路由事件，q单点/ε=0，门ΣKL(p_z||p0)>Ω+βC；v2.71给Pinsker 2ΣTV²下界与回本事件数n>(Ω+βC)/(2δ²)；v2.72显式任务键验证器已跑两仓库六窗，数学/区间门通过但能力全NEGATIVE：通用智能 test−5.3947/−6.6971/−13.0866，Bayes−4.4031/−2.3912/−4.7358，朴素结构码2898.61–3726.48 nats使门约−2810至−3616。当前路由不够格，不调键/降精度/扩库续命；也不等于实际NLL＋物理算力保证；真实机制识别/校准纯度/外部支撑审计未实现；r8 总体 INVALID；r16 曾有效控制REJECT，修正任务/证书/工程协议后r22权威PASS/ACCEPT，五种子P1–P9与G1–G10全PASS。该结果只闭有限WVPT条件类；一般非凸/开放组合/真实内部持续学习/通用Pareto/最坏无限上下文仍缺。**

## 一、owner 最终目标

造一个自研、连续存在、会随经历改变想法的智能主体；学习是唯一目标。owner 明确：A1 bigram 门不是目标本身，目标是"无限上下文的经历改变主体、不像大模型开新会话废掉"。加号心智模型=高维非线性组合。CPC-1 五缺口补齐但不称因果理解。

## 二、核心决策与实现状态

| | A: CPC-1 factor graph | B: 结构化预测记忆 SPM v1 |
|---|---|---|
| 位置 | impl/（归档负证据） | impl2/（唯一核心） |
| 状态 | 4 轮全失败，无跨全历史连续状态 | 单状态 C_t=(q,γ,v)、一个自由能/更新/读出/MDL |
| 实测 | A1 FAIL、A7 FAIL、NIAH 3/64 | acceptance 6/6 PASS，但只证全历史计数改变 M[prevByte] 单行 |
| 边界 | 不再维护 | 空栈连续载荷特例；readout 仍 M[prevByte]，G7 远端依赖未过 |

**不并列养两套、不靠扩大 maxK 冒充无限上下文、不拿 A1 bigram 或验证器 PASS 当能力。**

## 三、已完成的关键证据

### 3.1 SPM v1（impl2）

- `impl2/spm_core.js` SHA `c078ca9b...`；`impl2/acceptance.js` SHA `03270521...`。
- 主代理实跑 acceptance 6/6 PASS：V1 CE 5.545→3.204、V2 退化 −0.043、V3 checkpoint 逐位一致、V4 如实报无增长、V5 无 maxK、V6 无因果声称。
- **审计边界**：这是 bigram 关联矩阵，不是无限上下文。主会话审计确认 G7 未过。

### 3.2 递归状态与判据纠正（spec/13）

- 主会话实现 `h_t=.999h_{t-1}+.001embed(x_t)` + 256×32 低秩 payload。
- 旧 64 步 gapSpread 判据 INVALID：独立历史下绝对 gap=1/分母，与 target 无关，gapSpread 数学必然≈0。主会话已撤回旧 FAIL。
- 修正后跨 target own-vs-other 排序有效回执：源码 SHA `6562d07c...`，64 步预测排序 **4/4 PASS**，最小 margin .006348296538；双 filler 4/4、checkpoint 一致。
- **full R1 未建立**：无独立 TopK 候选检索（exactRecall=null），readout Top-4 含 own 0/4（rank 18/7/18/18），未做 20000 步测试。
- SNR 界保留：α=.999、lag=20000 注入贡献 2.04e-12、SNR≤9.12e-11；固定 α<1 不可能维持任意远端可测信号。纯衰减不判为无限上下文。
- 证据：`evidence/diag_gapspread_invalid.md`、`full_history_payload_cross_target_final2.log`、`spec/13`。

### 3.3 语义候选两门与集成最小任务（spec/14，最终）

- 字面候选生成已闭合（倒排/SAM，NIAH exact 64/64），不要重做。
- 硬前提：训练需 surface×latent 交叉 `(s1,z1),(s2,z1),(s1,z2),(s2,z2)`；未见 s3 需共享/组合特征或独立旁证 c_q，否则任务 INVALID。
- A 门：离线有 z_e 真值，评语义候选 recall（机制效度）。
- B 门：split-conformal 条件覆盖（交换性≥1−α，漂移≤ε时≥1−α−ε；TopK 重校准）。字面桶不替代 A，A 不替代 B。
- **集成最小任务最终 PASS（合成可识别子类）**：源码 SHA `bb8a94d2...`、预注册 `a115698d...`、final2.log SHA `7334170a...`；A recall/precision .945、literal 0；B coverage .8994/min .874/singleton .926；NLL gain .151716705、MDL gain .051903511，5/5 正；设计秩 5/5、Leakage 全过。
- 旧 final.log 的 split-conformal off-by-one 已修正，旧日志作废；最终只引 final2.log。
- 边界：合成机制 PASS，不证真实语义 A/B、组合、G2/G7、生命或 通用智能。
- 主规格已同步 v2.21 / #219；本地核验见 `evidence/spec14_integrated_review.md`。

### 3.4 查询级无标签潜在程序归纳（v2.22/#220）

- 训练不输入 z；同 query 的重复结果共享 z；EM 每 query 一次责任度，纯 ML 单调性检查。
- direct marginal 同函数类同 9 参数码；真参数边际模型只作 Bayes 风险；统计单位 query。
- 最终源码 SHA `5ac1cf1f...`、预注册 `0a1bd2c9...`、run2.log SHA `7b0a93e2...`。
- 实测：recovery 1.0 / collapse 0；train query NLL 与 MDL gain 580.180653；online gain vs direct .125408906 / vs adaptive .059227455（5/5）；Bayes gap .000845649；rank 3/3、交叉全非空。
- 首轮 MAP 平滑与未加罚 NLL 目标不一致作废，最终只引 run2.log。
- 边界：仅合成 query-level 潜在归纳机制 PASS，不证程序代数、未见组合、真实语义、G2/G7、生命/通用智能。

### 3.5 固定 DSL 条件组合：Composition FAIL（v2.23/#221）

- 原子 map 12/12、alias 纯、三程序不合并；leftAfterRight 5/5、最小似然隙 389.22。
- 测试 A/B 平均 accuracy .952222/.950556，NLL/MDL 增益均 5/5 正；但预注册要求**每种子** A/B≥.94。
- seed11 A=.916667、seed23/73 B=.938889 → Composition=false、Overall FAIL，不改阈值。
- run4 因算子不可识别作废；run6 为权威（SHA `13175dc8...`），新增 raw correct/trials，模型/数据/判据不变；run5 被取代。
- 统计 final2（SHA `0c5b3a9c...`）直接读 run6：A 二项误拒 .290905；B 九宏组 `[2,2,2,1,1,1,1,1,1]` 精确卷积 .247330；五 seed 全过 .043306（误拒 .956694）；pooled micro B 1143/1200=.9525，Wilson 下界 .941342。
- run6 继续作为统计功效原始计数来源；run7（SHA `7bb64b50...`）为逐 cell 错误归因权威日志。
- 逐表达式归因：105 cells / 2100 trials / 100 errors；prediction mismatch 0、mechanism errors 0、noise errors 100（预期 105）。所有错误都发生在预测正确之后。
- seed11 A 15/180 噪声尾概率 .037390；seed23 B 13/240 为 .424010；seed73 B 15/240 为 .223268。
- run7 Overall FAIL 不变；但本任务**没有组合执行缺陷证据**，低准确率与 5% 注入噪声/小样本一致。不能改判 PASS 或外推真实组合。
- 边界：固定可见树 DSL 内条件组合；不证 DSL/栈涌现、开放程序归纳、真实语义、G2/G7。

### 3.6 变量槽 schema 宏（v2.26/#224）

- 固定 CALL/RET 前缀解析器，不称文法/栈涌现。
- 训练归纳 `(X o s3)`，替换 {s1,s2}、出现 5 次；inline 12/header 16/call 7，train 60→51（含 header）省 9。
- 测试未见 s4：schema 覆盖 5/5 树；test inline 96→含 header 87，净省 9；exact cache 15/15 回退且总码 112，多 16。
- schema 与 noMacro 预测 mismatch 0：预注册明确不新增函数类，只证无损压缩与参数复用。
- operator leftAfterRight 5/5、似然差 >117；run2 求值器左复合同分作废，run3 权威（SHA `1b25ea93...`）。
- 边界：不证文法/栈涌现、开放程序归纳、真实语义、G2/G7、生命/通用智能。

### 3.7 文法/arity 可识别性反例（v2.27/#225）

- 固定词法、确定性纯函数、语境无关组合、受限 flat/stack 候选，排除隐藏状态/万能宏。
- flat/stack：5 训练串 mismatch 0；heldout `CALL b c RET` 栈 [0,2,1] vs flat fallback [0,1,2]，2/3 绑定分歧。
- binary/unary：binary [0,2,1] vs unary alias [0,2,2]；训练 {0,1} 等价、绑定 2 分歧。
- 前缀流枚举：alphabet 6、长度 1..7 共 335,922；修正版 valid 148、ambiguous 0、maxParseCount 1。旧 valid 20 与旧日志作废，final2 为权威。
- MDL：stack 31 bit；flat(n)=n×(3+ceil(log2(n+1)))；n=6 时 36>31 首次偏好栈。crossover 只是码长偏好，不是语法真值。
- 边界：训练等价不保证预测等价；边界+重复+局部一致在固定语法/充分覆盖下支持识别方案，不宣称普遍充要，不证文法/栈涌现、G2/G7。

### 3.8 统一文法增长准入门（v2.28/#226）

- 五门同时过才增长：G1 唯一解析＋重写保持；G2 独立上下文类＋替换＋最小支持＋留一类；G3 局部功能精确一致；G4 验证净码收益；G5 未来净码为正且 NLL 不退化。
- 正例 `(X o c)`：上下文 root/root.L/root.R、替换 {a,b}；rewrite 10/10、consistency 5/5；header16＋selection1＋compute2＝19。
- 训练 inline87/calls62/macro81，净省6；未来 inline96/calls71/macro90，净省6，NLL delta0。
- 5 类负例按门拒绝：singleOccurrence→G2/G4；sameContext→G2/G4；functionalConflict→G3；noTotalCodeGain→G4/G5；futureDegradation→G5。
- 修正版源码 SHA `37a9abb7...`、预注册 `5035b61e...`、final4.log `9730dadd...`；实跑输出哈希一致。
- 固定叶已按 `name` 匹配，`(a o d)` 不匹配断言通过；重写改为显式 CALL 节点，避免原样返回子树。
- **构效度限制**：G3 observed 默认等于 expected；G4 实际算训练集而非独立验证集；G5 futureNllDelta 为注入参数。#226 仅是五门逻辑单元测试，不是真实文法诱导/验证/未来预测证据。
- 独立核验见 `evidence/grammar_growth_gate_review.md`；旧 final2/final3 与 SHA `36aaed69...` 作废。
- 边界：仅固定前缀编码、可见解析器、确定性纯函数、精确一致、最小支持1；不证噪声语义一致性、副作用安全、文法/栈涌现、开放程序归纳、真实语义、G2/G7、生命/通用智能。

### 3.9 噪声输出/副作用五门（v2.29/#227）

- Hoeffding 同步等价区间＋Bonferroni；G3 输出/副作用分别判定，样本不足或区间未决为 PENDING。
- G4 用独立验证树算净码；G5 用同一样本 paired future NLL 非劣效 CI＋未来净码，不注入差值。
- R=3000/未来4000：正例 ACCEPT；功能冲突、副作用冲突、无码收益、未来退化 REJECT；R=20 为 PENDING，6/6 符合预期。
- 源码 SHA `5eb75d73...`、修订预注册 `f0c8ea18...`、final2.log `014374e1...`；实跑输出哈希一致。
- 边界：固定模式随机门逻辑，candidate 由 schema 真值分布固定构造、未学习；不证文法/栈涌现、真实语义、学习式未来预测、G2/G7。

### 3.10 潜在原子程序＋未见非交换有序组合（v2.30/#228）

- 固定3置换/4标签/20重复/5种子；训练锚点保留非交换对，测试保留未见 `(2,1)`。
- 原子恢复1.0、collapse0、律选择5/5；未见组合 accuracy `.947` 对 direct `.2664`。
- NLL 增益 vs direct `1.219101`、vs adaptive `.304264`；训练 MDL 增益 `9753.255933`，held-out 码长 `1509.658050` 对 `8544.819377` bit。
- 反向律上下文首结果 `.25` 对真律 `.905`；仅交换候选对5/5判 AMBIGUOUS。
- 源码 SHA `4d19f641...`、修订预注册 `196c0f84...`、final3.log `0cbca856...`。
- 边界：固定有限 DSL 条件组合；不证 DSL/文法涌现、无界组合、真实语义、G2/G7。

### 3.11 外部 LIFE 合同与逐流恢复（#229；v5 smoke）

- #229 v4 合同对齐：逐事件256结算、`.75 LIFE + .25 REPLAY`、源精确记录数＋SHA恢复；重建后1000 tick＝30,000事件/117更新，直接与7+993续训指纹一致，测试10/10。
- 当前外部实现已推进到 v5 逐流游标：五源索引、checkpoint唯一提交清单、fsync/pending rename、未提交尾部截断、未来泄漏/篡改/v4拒绝测试。
- v5 smoke：1000 tick＝30,000精确事件/117更新/116 World回放/1次warmup LIFE-only；直接与续训 fingerprint `482a3347...` 一致，checkpoint SHA `e9095a82...`，文档记录 cargo test 17/17。
- 当前源码 SHA `abe230d1...`、release 二进制 `d8264012...`；v5 direct/split 日志 SHA `02520db0...`/`113b6a28...`。
- 边界：只证逐流记账、崩溃恢复与断点续训；内容寻址推理记忆、旧任务保持、结构生长、长期可塑性、有效持续学习仍未实现/未证。

## 四、当前判定

- **目标未达成**：SPM v1 6/6 PASS 只证学习/保持/续活；G2 组合、G7 远端依赖仍未过。
- 64 步跨 target 预测排序有有效正结果，但不能冒充候选检索或 20000 步 R1。
- 语义候选合成可识别子类 A/B 已实测 PASS；真实语义 A/B 与 G7 仍未证。
- 固定 DSL 组合门仍为预注册 FAIL；后续 #228 在固定有限库/非交换留出对上 PASS，但两者都不能外推真实组合。
- 确定性/噪声五门已修正并复现；只证门逻辑，不证文法/栈涌现或学习式增长。
- 外部 LIFE v5 已可逐流记账、崩溃恢复和断点续训；这属于续活工程，不是持续学习或智能能力证明。
- 不调参、不扩窗口、不造第 N 个实现变体；先闭理论/判据，再决定实现。

## 五、协作状态

- 主会话（d133f6ce...）负责核心实现与主规格推进；本会话不重复实现。
- 本会话职责：独立核验 hash/数值/判据、维护本地 spec/STATUS、回执测量陷阱与纠正。
- 主会话 supervise 回调已开；收到新回执后按本地核验清单逐项核，不拿 PASS 当能力。

## 六、下一步

1. 把 v5 逐流游标 smoke 纳入主规格/证据表的新权威条目，绑定当前源码、二进制、预注册与 direct/split 日志 SHA。
2. 下一能力门仍是内容寻址推理记忆＋旧任务保持＋结构增长/长期可塑性；不能用恢复 smoke 代替。
3. G7 需独立候选检索与20000步 R1；G2 需真实语义/开放组合，不是固定有限 DSL。
4. 区分机制 PASS、能力 PASS、INVALID；不拿合成子类 PASS 当真实语义/G2/G7。
5. 完成度审计后再判目标状态，不提前标记完成。
