---
id: know-ext-measurement-protocol-v1
title: 测量协议 v1——把七条教训变成产物里自动带出来的字段与断言
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 一套冻结的只读"尺子"：分析单元=题目内容身份；三种分母强制并列；零假设必须在同侧同批复算并取两条基线较大者+聚类置换 p；"产出是否依赖输入"升为一等判据并要求阳性对照；判失必须归侧；时间只用 wall time；产物自带身份（脚本 sha256/git 状态/argv/只读声明）。判决词表与七条禁止表述给出"什么话不许说"。
tags: [测量协议, 统计判据, 零假设, 阳性对照, 可复算, 尺子]
source_paths:
  - C:/AI/小梦2/docs/architecture/测量协议-v1.md
  - C:/AI/小梦2/scripts/report_measurement_protocol.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "读全文 测量协议-v1.md（307 行）+ 定位唯一实现 scripts/report_measurement_protocol.py（89,703 B，已逐字抢救）"
deletion_readiness: ready
what_would_be_lost: "若删掉 C:/AI/小梦2，会失去协议的唯一实现（89,703 B 脚本，含置换检验/近邻控制/功效计算的具体实现）与 9 个根的历史产物；协议文本本身已逐字抢救。本卡+抢救的脚本足以按口径重实现，但**历史产物的再分析做不了**。"
salvaged_code:
  - code/ext-xiaomeng2/docs/测量协议-v1.md
  - code/ext-xiaomeng2/report_measurement_protocol.py
relations:
  - type: derived_from
    target: proj-ext-xiaomeng2
    evidence: "C:/AI/小梦2/docs/architecture/测量协议-v1.md:4 「唯一实现：scripts/report_measurement_protocol.py」；该脚本位于该仓 scripts/ 下"
---

## 结论

**这份协议把七条教训变成强制检查：每一条都落成产物里自动带出来的字段或断言，不是文档里的一句建议**（`:12`）。协议版本 `measurement-protocol-v1`，**冻结**：口径只能由本文件定义，任何改动都必须升 `PROTOCOL_VERSION` + 改脚本常量 + 重算历史结论（`:6, :296-297`）。

**性质**：只读。不写数据根、不改状态、不构造运行时、不启动主体；唯一允许的写动作是调用方显式给的 `--out`，且 `--out` 落在任何数据根之内时脚本**拒绝写**。**产出的数字一律 `is_acceptance_evidence: false`，`task_learning_verified` 恒 `false`** —— 尺子不当门（`:7-9, :298`）。

## 七条教训 → 字段/断言（对账总表，`:14-22`）

| # | 教训 | 落成的字段 / 断言 |
|---|---|---|
| 1 | 分析单元 = 题目内容身份 | `content_identity.unit / distinct_problems / repeat_multiplicity_histogram`；`sum_of_repeats_equals_judged_productions`（硬断言）；三种按题/按次率 |
| 2 | 零假设在同侧同批复算、取较大者、给聚类置换 p | `null_model.{constant_top_symbol, marginal_independent, max_of_two_baselines, clustered_permutation_p, verdict}` |
| 3 | "产出是否依赖输入"升为一等判据 | `input_dependence.*`；`proximity_control.exceeds_proximity_control`；`positive_control.*`；`self_checks.positive_control` |
| 4 | 判失必须归侧 | `side_attribution.*`；`by_side.*.stall_share_of_side_verifier_events`；`loss_attribution.*`；`silent_loss_check.status` |
| 5 | 时间一律 wall time + 断言 | `timing.{time_base, assertions[], raw_interval_observations, cycle_claim}` |
| 6 | 产物自带身份 | `artifact_identity.{script_sha256, script_git, argv, data_roots, read_only, protocol_version, seed, …}` |
| 7 | 判据只能有一套 | `denominator_names` + 三分母并列；`uniform_symbol_reference.not_a_criterion` |

## 成立条件与边界（每一条都能独立抄走）

**1. 分析单元是题目内容身份，不是含扫描序号的 id**（`:26-60`）。`chain_id`/`problem_id` 含"窗口内序号"，同一道题换个窗口就是新身份。链式题内容身份 = `(首句, A, op, c)`；单步 = `(语句, 规范答案)`。同题连续判定折叠为一次**呈现（episode）**。

- **硬自洽断言**：`Σ_题 重复次数 == 判定事件数`；不成立时这份报告**作废**（脚本仍写出 `false`，如实暴露）。
- **为什么**：旧口径下"同一道题换个窗口就是新身份"，训练侧 205 道题被算成 255 次、对照侧 79 道题被算成 283 次（重复 3.58×）⇒ **按次口径会把重复呈现当独立证据**，跨组"同口径"直接不成立。

**2. 三种分母强制并列，不许单独用"判定率"**（`:64-80`）：`all_verifier_events`（含 stall/空产出/INCONCLUSIVE）／`judged_productions`（按次）／`distinct_problems`（按题，**判据 headline 用这个**：重复呈现最少、最不容易被重复计数灌水）。两者不一致时**必须一起写**（不一致本身是信息）。旧文档的两种分母也并列：`V/全部`、`V/(V+F)`（"答了就答对"，把丢判定整块扔掉）。

**3. 零假设算法**（`:84-112`）：必须在**同侧、同批被判定题目**上复算，取两条基线中的**较大者** —— ① 恒定符号命中率 `P(答案 == 她最高频产出符号)`（并列时取字典序最小以保证可复算）；② 边际独立 `Σ_s P(产出=s)·P(答案=s)`，两个边际都来自这一侧这一批。判据：`observed_rate > max(基线①②)` **且** 聚类置换 `p < alpha` ⇒ `ABOVE_BASELINE`；低于基线用单侧正态近似，`p < alpha/2` 才算 `BELOW_BASELINE`（保守）。

- **置换怎么聚类**：把"题 → 答案"的标签**在题目之间整块重排**，保住①她的产出序列（顺序、题内一致、边际）②每题的呈现次数③本批答案多重集；被破坏的只有"哪道题的答案是哪个" ⇒ 零假设正是"她的产出与题目身份无关"。每个口径各一套置换，同 `--seed` 同结果。
- **不许硬编码**：脚本里**没有** 1/10、1/11 这两个常量；参考值 `1/本批出现过的不同答案个数` 当场复算且带 `not_a_criterion: true`。
- **为什么**：旧的"迁移显著（合并 13.84%、z=+2.95）"是在 1/11 下算的；换成同侧同批的频率先验基线（19.75–25.64%）后**一条都没超过** ⇒ 那条结论作废。

**4. 一等判据：产出是否依赖输入**（`:118-152`）—— **不依赖答案分布、不依赖乱猜线**，是任何"读题"的**必要条件**。统计量：同一道题被多次呈现时"她重复同一符号"的实测频率（报题内多数份额与题内两两一致率两个形态）。

- **时间近邻控制（强制）**：同题多次呈现往往在时间上更近，而她的产出序列本身有强自相关（相邻决策同符号率 0.3–0.4），不做控制就会把自相关误读成"读题"。⇒ 先按 episode 折叠，再与**同一滞后的其它题对**一致率比较（权重 = 同题对的滞后直方图）。
- **判定规则（`LIT` 需同时满足）**：①置换 `p < alpha`；②实测一致率 > 零分布均值；③同题对一致率 > 同滞后控制 + 1.96×SE。
- **阳性对照（强制）**：`copy`（从只读语料建"语句→印出来的答案"映射，只用语料里真印出来的东西，不跑真机、不写状态）与 `oracle`（产出 = 环境自己的规范答案）。**对照不亮 ⇒ 该统计无效，报告必须自己判自己无效**（`INVALID_NO_CONTROL_LIT` 时该题族的 input_dependence 结论作废）。材料不印答案时 `copy` 控制**结构性不亮**（`dark_reason: materials-print-no-answers`），这是材料属性不是判据失效 ⇒ **判据有效性以 `oracle` 控制为准**。

**5. 判失必须归侧，不许静默丢弃**（`:158-175`）：判失理由码只有 `stalled-window` 与 `after-observation-unavailable`。归侧只用读得到的事实：有源路径的按源文件名词干判侧（`train`/`heldout`/真实教材文件名）；没有源路径的按它落在哪个**运行窗口**（由 `production_run_start/end` 的 wall 时间戳给出）归到该窗口的侧；窗口里一条有源事件都没有 ⇒ 记 `unattributed`，**绝不猜**。`silent_loss_check.status` 检查"总体判失占比 ≥ 20% 却只报总体数字"这种情形。**为什么**：旧报告里 22–26% 的判定事件被静默排除在每个分母之外。

**6. 时间只用 wall time**（`:181-193`）：`monotonic_ns` 跨段不可比（旧尺子据它算出过 68 小时的"周期"）。周期定义 = **同一运行内**相邻两次 `production_action` 的 wall 间隔；换源/换运行之间的间隔**不是**周期。三条断言：`wall-time-is-the-only-time-base`；`monotonic-clock-agrees-with-wall-order`（不成立则 `monotonic_ns` 一律不用于任何时长结论）；`cycle-within-10x-declared-cadence`（不通过 ⇒ `cycle_claim.status = REJECTED_BY_TIMING_ASSERTION`，**不给任何周期结论**，只留原始观测；`--strict-timing` 时退出码 3）。

**7. 产物身份字段（缺一不合格）**（`:199-214`）：`protocol_version`／脚本 `script`/`script_path`/`script_sha256`／`script_git.tracked`/`.state`（**如实报告** git 跟踪状态，本协议不许 commit）／`argv`/`cwd`／`data_roots`/`corpora`／`run_declarations`（`steps`/`window_codepoints`/`advance_codepoints`/`read_cadence_seconds`，**读不到记 `null`，不许用缺省值假装知道**）／`wall_start_ns`/`wall_end_ns`/`wall_span_seconds`／`read_only: true` + `read_only_scope`／`wrote_files`（默认空）／`seed`/`permutations`/`cluster_bootstrap`/`alpha`/`power`。另有 `self_checks`：时间断言、阳性对照、静默丢事件、三分母。

**8. 材料验收条件（前置）**（`:218-230`）：材料不满足就不许拿它测"算"。复扫并报：①答案分布是否被拉平（等频 ⇒ "恒定发某个符号"的期望恰为 1/符号数，频率先验买不到分）；②是否印答案（`printed_answer_share` ⇒ 这份材料只能测"抄"）；③两侧题目实例零重叠（由构建清单 `split.json` 声明）；④不满足前两条 ⇒ `REJECTED_PRIOR_BUYS_POINTS`（先验可以买到分，任何"高于乱猜"的声明在这份材料上都不成立）。

**9. 运行设计消混淆，不能靠事后统计补救**（`:236-246`）：两侧交错或顺序对调（同一根两段式训练段→留出段时**必须**再做一根顺序对调，否则"侧别"与"运行时长/耗时增长"完全混淆 —— 旧数据正是训练先、留出后且每周期耗时在同根内线性增长）；两侧权重可比（对照侧按实验侧题目出现序列**逐条渲染**，同一多重集同一顺序）；换源时间戳必须落在事件里；**一根不算复现**（结论必须至少两根且运行顺序不同）；长跑前先解决耗时增长。

**10. 最小可测效应与所需题目数**（`:250-267`）：基线 `p0 = max(基线①②)`；题内相关 `ρ=(MSB−MSW)/(MSB+(m̄−1)MSW)`（负值截断到 0）；设计效应 `DEFF = 1 + (m̄−1)·ρ`；`n_eff = (z_α√(p0(1−p0)) + z_β√(p1(1−p1)))² / (p1−p0)²`，`所需不同题目数 = ceil(n_eff × DEFF)`；产出给 `p1 = 1.25×/1.5×/2.0×` 基线三档与现有 n 下的 `minimum_detectable_effect`。**读法**：旧设计的 320 周期固定长度与题空间（720 题面）失衡、覆盖只有 28.5%，"迁移率"的置信区间没有意义。

## 证据

- 判决词表：`ABOVE_BASELINE` / `INDISTINGUISHABLE` / `BELOW_BASELINE` / `INSUFFICIENT_SAMPLE` / `LIT`/`DARK` / `REJECTED_BY_TIMING_ASSERTION`（`:273-280`）。
- **七条禁止表述**（`:282-290`）：①用单一口径的"判定率"而不给三种分母；②判失占比 ≥ 20% 时只报总数字（必须先归侧并列）；③用 1/10、1/11 或任何硬编码常量当判据；④用 `monotonic_ns` 算周期或跨段时长；⑤在阳性对照不亮的题族上声称 `LIT`；⑥把"按题任一尝试率"当成"首次尝试率"（前者对重复呈现更宽松）；⑦**结论允许是"作废"与"不可判定"——如实写比写好听的更有价值**。
- 实现勘误（不改口径，只把实现改回本文件已写下的规定，`:300-307`）：① `input_dependence.criterion_valid_on_material` 恒 `false` —— 实现读错 `positive_control.by_family` 的键名（找 `criterion_lit`，实际是 `input_dependence_valid`），与同一份产物里的 `positive_control.verdict = VALIDATED` 自相矛盾 ⇒ 按"以 oracle 控制为准"改回，9 个根现在全部 `true`；② "页面上印出来的数字"没排除前导零（`2*3=06` 旧实现算"印了答案"）⇒ `_read_digits_after` 拒绝前导零。两处报告用同一 `--seed 20260921` 重算。

## 反例 / 已被证伪的相关说法

- **"迁移显著（合并 13.84%、z=+2.95）"** —— 在硬编码 1/11 下算的；换成同侧同批频率先验基线（19.75–25.64%）后一条都没超过 ⇒ 该结论作废（`:111-112`）。
- **"按次判定率"** 作为跨组同口径：被重复呈现灌水（3.58× 重复）⇒ 不可用（`:58-60`）。
- **"monotonic 周期 68 小时"**：`monotonic_ns` 跨段不可比 ⇒ 该数字作废（`:181-182`）。
- **"高于乱猜线即有读题能力"**：在被拉平/印答案的材料上与无阳性对照时都不成立（`:218-230, :148-152`）。