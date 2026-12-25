---
id: proj-ext-language-corpus
references:
  - code/ext-language-corpus/_qc_full.py:6-53
  - code/ext-language-corpus/_repair_jsonl_boundary.py:8-9
  - "无外部参考（自产语料；内容由 _append_880xxx.py 生成，无设计文档）"
title: D:\语言能力语料——用编号脚本逐样本生成的"认知纪律"对话语料（口径 + 16 类硬校验）
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: 208 文件 / 0.09 GB（含 sft_ready）。主语料由 `_append_880xxx.py` 逐样本生成（sessions/events/checks/feedback_links 四层结构），配 16 类硬错误校验（重复 id、会话引用、时间倒流、revision 指向前序 id、check 支持集先于目标、feedback 动作先于结果）。语料是原料，脚本才是知识。
tags: [语料, 编号追加, QC, 事件链, 数据模型, material-only]
source_paths:
  - D:/语言能力语料
  - D:/语言能力语料/_qc_full.py
  - D:/语言能力语料/_append_880030.py
confidence: high
unread: false
material_only: true
extraction:
  read_level: full
  files_read: 7
  notes: "读 _qc_full.py(60行，16 类硬校验全文)、_append_880030.py(前70行，含数据模型与设计意图)、_fix_880010_feedback.py、_fix_880013_check.py、_repair_jsonl_boundary.py、_repair_880009_causality.py、_run_pending_880037_040.py、_inspect_event_ranges.py；**31 个脚本 / 548,884 B 已逐字抢救**（`code/ext-language-corpus/`）。未读主语料本体（原料）；2026-12-18 复核 208 文件 / 0.09 GB（新增 convert_to_sft.py + sft_ready/ 共 13 文件），未读 sft_ready 语料本体"
deletion_readiness: partial
what_would_be_lost: "**② 原料能不能拿回来的答案**：主语料是**由脚本生成的**，而 31 个生成/修补/校验脚本已逐字抢救 ⇒ 主体可重建；**但有三处不确定性**：(1) 编号 **880022–880029 缺失**（本卡实测：存在 880007-008、009、010-012、013-015、016-018、019-021、030–040；中间一段没有对应脚本）——**不判断是未编写还是被删**，重建时无法补齐；(2) `_append_880007_008.py` 等 17 个生成脚本内含**逐字对话文本**，即原料本身，虽已抢救但**属于原料而非过程**，其可读性/完整性未逐条复核；(3) 根目录无版本控制（无 `.git`）⇒ 若有人改写主播料，**没有历史可比**。⇒ 判 `partial` 而非 `ready`。"
salvaged_code:
  - code/ext-language-corpus/_MANIFEST-sha256.tsv
  - code/ext-language-corpus/_append_880007_008.py
  - code/ext-language-corpus/_append_880009.py
  - code/ext-language-corpus/_append_880010_012.py
  - code/ext-language-corpus/_append_880013_015.py
  - code/ext-language-corpus/_append_880016_018.py
  - code/ext-language-corpus/_append_880019_021.py
  - code/ext-language-corpus/_append_880030.py
  - code/ext-language-corpus/_append_880031.py
  - code/ext-language-corpus/_append_880032.py
  - code/ext-language-corpus/_append_880033.py
  - code/ext-language-corpus/_append_880034.py
  - code/ext-language-corpus/_append_880035.py
  - code/ext-language-corpus/_append_880036.py
  - code/ext-language-corpus/_append_880037.py
  - code/ext-language-corpus/_append_880038.py
  - code/ext-language-corpus/_append_880039.py
  - code/ext-language-corpus/_append_880040.py
  - code/ext-language-corpus/_qc_full.py
  - code/ext-language-corpus/_qc_880007_008.py
  - code/ext-language-corpus/_qc_full_main.py
  - code/ext-language-corpus/_fix_880010_feedback.py
  - code/ext-language-corpus/_fix_880013_check.py
  - code/ext-language-corpus/_fix_880019_021.py
  - code/ext-language-corpus/_fix_batch_016_018.py
  - code/ext-language-corpus/_repair_jsonl_boundary.py
  - code/ext-language-corpus/_repair_880009_causality.py
  - code/ext-language-corpus/_repair_refs_880007_008.py
  - code/ext-language-corpus/_run_pending_880037_040.py
  - code/ext-language-corpus/_locate_jsonl_break.py
  - code/ext-language-corpus/_inspect_event_ranges.py
reproduce: |
  A. 重建主语料（逐样本、可幂等）
     1) 目标文件：`语言能力语料/小梦中文语言能力超长主语料.jsonl`（一行一个 JSON 对象，UTF-8，`newline='\n'`，`json.dumps(o,ensure_ascii=False,separators=(',',':'))`）。
     2) 按 sample_id **升序**依次运行生成脚本：`_append_880007_008.py` → `_append_880009.py` → `_append_880010_012.py` → `_append_880013_015.py` →
        `_append_880016_018.py` → `_append_880019_021.py` → `__append_880030.py`…`_append_880040.py`（每个脚本自包含：把 sessions/turns 组装成一条记录并 append）。
     3) **幂等运行器**（样板 `_run_pending_880037_040.py`）：先扫主语料收集已存在的 `sample_id` 集合；若目标 id 已存在则 `SKIP_EXISTS`；否则 `subprocess.run([sys.executable, script])`，**returncode≠0 立即终止**；结束时打印主语料字节数。
     4) 缺失段（**880022–880029**）没有对应脚本 ⇒ 不得凭编号范围假设它们存在（契约同源规矩：不以编号范围猜集合）。
  B. 结构性修补（只在 QC 报出对应错误时跑；每条都自带"必须先自证唯一命中"的保护）
     1) `_repair_jsonl_boundary.py`：两个 JSON 对象之间缺换行（needle `}]}{"sample_id":"xm_chat_880007"`）⇒ **先断言命中次数恰为 1**，否则 `SystemExit`，再替换并打印新字节数。
     2) `_fix_880010_feedback.py`：把 `feedback_links` 里 scope 含「缓慢移动目标」的项的 `action_event_id` 重指到**唯一**匹配的 assistant 事件（候选数≠1 即 `SystemExit`）；纯文本 marker：「提前约定这类目标不计数」。
     3) `_repair_880009_causality.py`：把 `checks` 中 `required_facts` 含「试点班与对照班分数变化不能直接解释为AI因果效果」的项的 `target_event_id` 重指到唯一匹配的 assistant 事件（「对，而且试点老师为了这个单元很可能投入了额外反馈」）；候选数≠1 即退出。
     4) 定点检查类：`_qc_880007_008.py`、`_qc_full_main.py`、`_repair_refs_880007_008.py`、`_inspect_event_ranges.py`（按 (start,end) 区间打印事件供人工复核）。
  C. 验收判据：`_qc_full.py` 必须打印 **QC_OK**（有任何 error 会打印前 100 条并 `SystemExit(1)`）。它一次跑完 16 类硬校验：
     ① blank_line（空行）② json_parse ③ duplicate_sample_id ④ duplicate_event_id ⑤ bad_session_ref（事件的 session_id 必须在 sessions 里）
     ⑥ bad_train_target（`train_target` 必须等于 `role=='assistant'`）⑦ bad_time（`observed_time` 必须是可解析 ISO）⑧ time_backwards（同一 sample 内 observed_time 不得回退）
     ⑨ bad_revision_ref（`revision_of` 必须指向存在的事件）⑩ revision_not_prior（`int(rev[1:]) < int(eid[1:])`）
     ⑪ check_bad_target / ⑫ check_target_format ⑬ check_bad_support / ⑭ check_support_not_prior（`support` 必须先于 target）
     ⑮ feedback_bad_action/outcome（两个 id 必须存在）⑯ feedback_not_forward（`action_id < outcome_id`）
     另打印 LINES / EVENTS / BYTES / ERRORS / TYPES（按 `primary_type` 分布）/ LAST（最后 10 条）。
  D. 数据集契约（重建时必须一致）
     每行字段：`sample_id`（`xm_chat_8800NN`）、`sessions`[{`session_id`,`started_at`}]、`events`[{`event_id`,`role`,`content`,`session_id`,`train_target`,`observed_time`,`revision_of`}]、
     `checks`[{`target_event_id`,`support_event_ids`,`required_facts`}]、`feedback_links`[{`action_event_id`,`outcome_event_id`,`scope`}]、`primary_type`。
     `_append_880030.py` 的结构：`sessions` 用绝对 ISO 时间（该样本为 2031 年）、`T(session, role, content)` 追加 turn 并把 assistant 标 `endogenous`、user 标 `user_assertion`。
relations:
  - type: evidence_for
    target: know-ext-evidence-preservation-and-retraction
    evidence: "C:/AI/新版小梦/docs/EVIDENCE-PRESERVATION-POLICY.md 的 R2（禁删负结果）与本卡的 QC 口径同源：都是「先自证唯一命中再改、改完必须能被复算」的纪律；本卡的 `_repair_jsonl_boundary.py:8-9` 就是「count!=1 即 SystemExit」的实例"
---

## 是什么

`D:\语言能力语料` 是**用编号脚本逐样本生成**的中文语言能力对话语料工作区：**208 文件 / 0.09 GB**（2026-12-18 复核；2026-11-02 为 195 文件 / 0.02 GB）。语料本体是原料（本卡不搬），**脚本与校验口径才是知识**。

### 2026-12-18 复核（实测；判档不变 partial）

- 全目录实测 **208 文件 / 93,624,769 B（0.09 GB）**（`Get-ChildItem -Recurse -File -Force | Measure-Object Length -Sum`）；较 2026-11-02 卡（195 文件 / 0.02 GB）**+13 文件 / +0.07 GB**。
- 新增件：`convert_to_sft.py` 38,647 B（12-10 13:15:34）＋ `sft_ready/` 12 文件 / 67,073,135 B（0.062 GB，12-10）。`convert_to_sft.py` 自述是「事件流 jsonl → life.perceive/learn_step 可直接吃的 token 序列」转换器（Qwen3.5-9B tokenizer、life id 空间、超长 4096 切窗），子命令 inventory/clean/convert/pool/verify/all，输出 `D:\语言能力语料\sft_ready\`。
- `sft_ready/` 关键实测：`clean_all.jsonl` 23,390,951 B；`sft_tokens.jsonl` 37,808,062 B；`verify.json` 记 n_segments=4681、n_roundtrip_checked=4681、n_fails=0、targets_missing=0、target_tokens=875561、total_tokens=1612021、overall_target_ratio=0.5431；`pool_stats.json` 记 n_pool=2000、bad=0、overlap_with_sft=0。**本卡未读这些文件的本体**。
- 依赖接线：`D:\生命循环\cycle.py:1269` 的默认 `--data` 指向 `D:\语言能力语料\sft_ready\clean_all.jsonl`（非课程/非流式路径用）；该默认值与 12-10 新增件是这次的直接新事实。
- 判档：新文件是原事件流语料的转换派生；`partial` 的两条依据（880022–880029 脚本编号缺口、无版本控制）没变，`deletion_readiness` 仍 `partial`。

## 数据结构（重建必须一致）

主语料 `小梦中文语言能力超长主语料.jsonl`，一行一条：

| 字段 | 内容 |
|---|---|
| `sample_id` | `xm_chat_8800NN` |
| `sessions` | `[{session_id, started_at}]`（绝对 ISO 时间；`_append_880030.py` 用 2031 年） |
| `events` | `[{event_id, role, content, session_id, train_target, observed_time, revision_of}]` |
| `checks` | `[{target_event_id, support_event_ids, required_facts}]` |
| `feedback_links` | `[{action_event_id, outcome_event_id, scope}]` |
| `primary_type` | 样本类型 |

生成器结构（`_append_880030.py`）：`T(session, role, content)` 追加对话轮次，assistant 标 `endogenous`、user 标 `user_assertion` —— 即**每一轮都带"这是内生想法还是用户断言"的标注**。

## ★ 语料在教什么（从已读内容归纳，非猜测）

`_append_880030.py` 的 70 行内容（一场机器人比赛的全过程记录）反复演练同一套**认知纪律**，条目可直接复用为"事件记录规则"：

1. **把时间拆成四个不同字段**：计划时间 / 实际发生时间 / 系统显示时间 / 你第一次看到的时间（原文："那就从一开始把'计划时间、实际发生时间、系统显示时间、你第一次看到的时间'分开"）。
2. **不为未知填值**：广播说"顺延、时长未知"时，原文明确"这里不要替广播补一个预计恢复时间"。
3. **过期信息不能覆盖现场信息**："网页旧时间不能覆盖现场广播"。
4. **区分"公布时间"与"计划时间"**：10:03 是新赛程公布，10:25 是计划开赛；再与实际开赛 10:34 分列。
5. **冲突来源并列保留，不自行判定**：12:08 大屏 58:55 与 12:12 官网 54:55 并列，等裁判说明；正式结果 54:55，原因是一个 4 分方块判无效；**"不要删，可以标'初显、后更正'"**。
6. **不许把事后诊断倒写成当时已知**："这属于赛后诊断，不要倒写成比赛过程中已经知道原因"⇒ 可记"10:50 后复盘推测"。
7. **程序性事实要记全**：申诉窗口（成绩确认后 15 分钟）、谁能提（队长）、证据可采性（视频不作为即时判罚依据）。
8. **以官方为准 vs 估算分开**：称重 14.62 kg、加保护板后估 14.74 kg、官方秤 14.76 kg，都不互相覆盖。

⇒ **这份语料的真正价值是"证据与时间的纪律"**，不是语言多样性；这也是它能与 `know-ext-evidence-preservation-and-retraction` 直接对话的原因。

## QC：16 类硬错误（`_qc_full.py`，全在则必须 QC_OK）

| 组 | 校验 |
|---|---|
| 结构 | 空行、JSON 解析失败、`sample_id` 重复、`event_id` 重复 |
| 引用 | `session_id` 必须在 `sessions` 内；`revision_of` 必须指向存在事件；`check.target/support` 必须存在 |
| 时序 | `observed_time` 必须可解析 ISO 且在样本内**不回退**；`revision` id 必须**早于**本事件；`support` 必须早于 `target`；`feedback.action` 必须早于 `outcome` |
| 语义 | `train_target` 必须等于 `role=='assistant'` |

输出：`LINES / EVENTS / BYTES / ERRORS / TYPES / LAST`（最后 10 条），有错时打印前 100 条并退出码 1。

## 修补脚本的三个可复用动作

1. **边界修补**：断言"缺失换行"的出现次数**恰为 1** 才替换（`_repair_jsonl_boundary.py:8-9`）。
2. **按唯一文本锚点重指引用**：候选数 ≠ 1 就退出（`_fix_880010_feedback.py:9`、`_repair_880009_causality.py:9`）—— **不许"大概指向最像的那条"**。
3. **幂等批处理**：先读已有的 `sample_id` 集合，存在即跳过（`_run_pending_880037_040.py`）。

## 坑与教训

1. **编号有洞**：880007–880008、009、010–012、013–015、016–018、019–021、030–040 有脚本；**880022–880029 没有**（本卡实测）。**不判断是未写还是被删**，但重建时不能假设它们存在。
2. **生成脚本里含原料**：`_append_*.py` 内联了逐字对话文本 ⇒ 抢救它们等于同时抢救了原料；但**这类脚本不是"过程文档"，读它才能知道口径**。
3. **没有版本控制**：该根无 `.git` ⇒ 改写主播料无历史可比（只能靠 QC + 幂等器）。
4. **`observed_time` 用未来年份（2031）**：作为训练数据的时间语义是设计的，不是错误；但任何"按当前时间过滤"的脚本都会把它筛掉。
5. **id 语义是结构的一部分**：`revision_not_prior` / `support_not_prior` / `feedback_not_forward` 都靠解析 `e<number>` 的**数值大小**比较 ⇒ **id 不能随便换格式**（换 UUID 会让这三条校验全部失效）。

## 待办 / 可清理项

- 本卡不删除任何东西；`__pycache__/` 可作清理候选（**仅建议**）。
- 未读：主语料本体与 `_qc_880007_008.py`/`_repair_refs_880007_008.py` 的逐行实现（已抢救，未读）。

> **删除就绪度口径**：`D:\语言能力语料` 能否删除以本卡为准（本项目唯一 project 卡），当前 **`partial`** —— 生成与校验脚本已全量在库（主语料可重建），但编号 880022–880029 的缺口无法补齐，且无版本控制。

## ★ 原理（它为什么这么做 / 机制是什么）

**把"证据纪律"写成语料本身**：每条样本的四层结构（`sessions/events/checks/feedback_links`）+ 16 类硬校验，强制"计划时间/实际时间/系统显示时间/第一次看到时间"分列、冲突来源并列保留、事后诊断不倒写成当时已知 —— 语料既是语言材料，也是**事件记录规范的训练材料**。

## ★ 参考了什么

- **无外部参考（自产语料）**：内容由 `code/ext-language-corpus/_append_880xxx.py`（17 个脚本）逐字生成，**没有论文、上游仓库或抓取件**。
- **校验口径（自持）**：`code/ext-language-corpus/_qc_full.py:6-53`（16 类硬错误清单与实现）。
- **修补方法论（自持）**：`_repair_jsonl_boundary.py:8-9`（命中数≠1 即退出）、`_fix_880010_feedback.py:9`、`_repair_880009_causality.py:9`（按唯一文本锚点重指引用）。
- **若要追溯"设计意图"**：只能从生成脚本内联的对话内容里读（**没有单独的设计文档**）—— 这是原始项目记录缺失，本卡不代为推测。
