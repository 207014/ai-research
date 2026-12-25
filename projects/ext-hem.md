---
id: proj-ext-hem
references:
  - D:/嵌合/docs/B0方案书.md
  - D:/嵌合/docs/T1理论关卡.md
  - D:/嵌合/docs/T1-G4.1口径修订.md
  - D:/嵌合/docs/实现注记.md
  - D:/嵌合/docs/状态与文档索引.md
  - D:/嵌合/docs/总任务计划-收口.md
  - D:/嵌合/manifests/b0_receipt.json
  - D:/嵌合/README.md:24
  - "外部论文/上游仓库未记录"
title: 嵌合（CNO Runtime）——"强杀后能自己恢复"的最小原生生物候选基底
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: "独立于 D:\智能涌现 M6 世界的 CNO 运行时。B0 已过（b0_receipt 的 b0b 72/72 checks=18 runs、b0d 24/24；102 runs），此后 T1/T2/B1/C1/B2/B3/B4/B5/U/V/T 均有回执；P1–P3/P5 于 2026-11-04 追平，P4 第三方复算待外部执行。仍活跃 ⇒ keep。"
tags: [嵌合, CNO, 崩溃恢复, checkpoint, exactly-once, 故障注入]
source_paths:
  - D:/嵌合
  - D:/嵌合/cno_runtime
  - D:/嵌合/work/verify
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 8
  notes: "2026-12-18 复读 README.md(98行)、docs/状态与文档索引.md(222行)、docs/总任务计划-收口.md(99行)、manifests/b0_receipt.json、docs/M4A_NOTES/M4B_NOTES/M5_IMPLEMENTATION_VALIDATION/M6 等（位于 D:/智能涌现）；实测全部目录、receipts 24 个与 manifest。**未逐行读** protocol.py/checkpoint.py/organism.py/runner.py 内部实现，也未读 work/verify/B0_独立复核报告.md 正文；11-04 的 receipts 只读了索引汇总、未逐字段复算。"
deletion_readiness: keep
what_would_be_lost: "**该项目 2026-11-04 仍在推进**（docs/总任务计划-收口.md 日期 2026-11-04；receipts 24 个、docs 24 个、work 7,451 文件 43,128,223 B、cno_runtime 92 文件 765,706 B、tests 20 文件 240,621 B）⇒ 现在删会丢掉进行中的 CNO 线。B0 的 work/runs 原始 receipt 与 B0 verify 大文件虽部分已复制（15 个 B0 文件），但**11-04 新增的 work/c1（203 文件 30.7 MB）、work/verify（4,475 文件 5.0 MB）、work/u（222 文件 2.7 MB）等原始 run 树未抢救**；本卡只补了 docs/receipts/manifests 的 55 文件 532,343 B 快照。"
salvaged_code:
  - code/ext-hem/protocol.py
  - code/ext-hem/checkpoint.py
  - code/ext-hem/organism.py
  - code/ext-hem/runner.py
  - code/ext-hem/__init__.py
  - code/ext-hem/verify/recompute.py
  - code/ext-hem/verify/report.py
  - code/ext-hem/verify/state_verify.py
  - code/ext-hem/verify/output_verify.py
  - code/ext-hem/verify/crosscheck.py
  - code/ext-hem/verify/B0_独立复核报告.md
  - code/ext-hem/verify/recompute_raw.json
  - code/ext-hem/verify/state_verify.json
  - code/ext-hem/status_20261104/docs/状态与文档索引.md
  - code/ext-hem/status_20261104/docs/总任务计划-收口.md
  - code/ext-hem/status_20261104/manifests/b0_receipt.json
  - code/ext-hem/status_20261104/receipts/b1_receipt.json
  - code/ext-hem/status_20261104/receipts/c1_receipt.json
  - code/ext-hem/status_20261104/receipts/b2_receipt.json
  - code/ext-hem/status_20261104/receipts/u_receipt.json
  - code/ext-hem/status_20261104/receipts/v_receipt.json
  - code/ext-hem/status_20261104/receipts/t_receipt.json
  - code/ext-hem/status_20261104/receipts/p5_scale.json
relations:
  - type: derived_from
    target: proj-ext-emergence
    evidence: "D:/嵌合/README.md:3 —— 「D:\\嵌合 是一个全新的独立项目……**不依赖** D:\\智能涌现 的 M6 世界」；:12-20 明确不做 M6 物质世界。这是分叉关系（derived_from 表示从母本衍生/拆出），不是依赖关系"
---

## 是什么

`D:\嵌合` 是验证"**计算基底上的原生生物候选**"的独立项目。当前阶段 **B0 已实现并通过验证**（`README.md:5`）。**B0 只验证两件事**（`:7-10`）：

1. 进程被**强制终止**后，主体可以从自己的持久状态恢复；
2. 最近状态被破坏后，主体能**自己检测、回滚**到最近的有效状态，并继续运行。

**明确不做**（`:12-20`）：M6 物质世界、二维地图、GPU、遗传突变、人类评分、多主体生态、连续思维或 通用智能 宣称。**"先证明'自维持'这个最低门槛，再增加复制、工具、迁移和进化。"**

## 2026-11-04 最新状态（优先于本页下方的 B0 描述）

`docs/状态与文档索引.md`（标题「截至 2026-11-02」，文件 mtime 2026-11-04 04:31）与 `docs/总任务计划-收口.md`（2026-11-04）显示项目已从 B0 扩到多层；两者已逐字复制到 `code/ext-hem/status_20261104/docs/`。以下为原文档汇总，**本卡未逐字段重算 receipts**：

| 层 | 状态（原文档） | 关键读数 |
|---|---|---|
| B0 | 已通过 | `b0_receipt.json`：b0b 72/72 checks（`per_kill` 六处各 12/12 = 18 runs × 4 检查；README 的 18/18 指 runs）、b0d 24/24（8 类 ×3 seed）；`process_runs=102`；duplicate/missing=0；第三方复算 102 run 逐字段一致、297 slot 有效 |
| T1 仪器 | 已通过 | 25 seed×2048 episode×96 步×4 臂=19,660,800 步；known_positive Δ(no_next)=0.125323（预注册 0.1255232705）；null |Δ|=0.000180；G6/G6b 到机精 3.3e-16 |
| T2 未见情境 | 已实现并跑完冻结尺度 | Δ=0.125358（99% 下界 0.125337）；label flip 0.125345；source holdout 0.125358；b2 负对照不可判定 |
| B1 最小闭环 | 已通过 | 3 seed×1536 episode×4 臂：holdout 1.000；no_write 0.49–0.51；state_reset 0.865–0.904；replay 0.49–0.51；重启保持差 ≤0.02 |
| C1 核心主体 | 已通过 | 5 seed×128 episode×96 步；Δ均值 0.173194（解析 0.185524），99% 下界 0.159612；frozen 0；3 次强杀（tick 1000/2000/3000）+坏 slot 回滚，final_state 逐位等，REPLAY=0 |
| B2 群体主脑 | 已通过 | Q_A=212.6 vs Q_C=62.4（比 3.407≥2）；错采纳 10.6 vs 0.6；holdout 0.900 vs 0.5125；11 项恢复不变量全过 |
| B3 跨基底 | 已通过 | 最大查询 44 ≤48；表正确率 1.000/1.000/0.917；硬编码对照 1/0/0 |
| B4 复制/变异 | 已通过 | m=1 56/56 保持；m=2 1372/1372；m=3 0/19208；三种恢复链变异 fail-closed |
| B5 需求驱动 | 已通过 | 隐藏验收 1.000、修复 1.000、只重试 0、写死 0.125；重启后 digest 逐位等 |
| U 通用层 | 已通过 | 516 特征、logistic+AdaGrad 同代码同超参；情境 Δ0.1239；8 位奇偶全基 1.000 vs 只一阶 0.4967；20 步延迟带迹 1.000 vs 去迹 0.5033 |
| V 状态机 | 已通过（**状态机检查，不是沿真实轨迹的证据**） | h 积分/可写/干预特异性（比值比 |ratio−1|=2.45≥0.5）/清零回先验 |
| T 训练场 + formal v1 | 已通过 | T 三难度逼近 Bayes gap≤0.06；formal 768k 步 gap 0.0214 |

**P 轮（2026-11-04，`docs/总任务计划-收口.md §5`）**：P1 根因改为「评测样本太少（8 episode，方差 0.03）」，修到 2000 episode 后查表学习器 0.5633 vs 理论 0.5637；P2 记忆建在充分统计量上 0.5078 ≤0.5210（无记忆 0.6932）；P3 情境 0.5089、代数 0.0027、A→A′ 0.5089（零重学）；P5 四族×百万步 0.5065/0.5099/0.00026/0.0058（175k 步/秒）；**P4 仍需外部第三方复算**。文档同时撤销三条旧结论：0.028 欠拟合底是抽样噪声；AdaGrad 收敛率瓶颈不存在；记忆通道饱和实为需充分统计量。
**边界（总任务计划 §4）**：即使十一关+U+V+T 全过，只说「零件齐、尺子准、能学、能恢复、能共享、能变异、能训练」；不说 通用智能/长成/连续意识。「通用」仍缺第二不变性类别；「连续思维」仍缺沿真实轨迹证据；「自进化」仍缺变异-选择闭环。这是 `keep` 的直接理由：项目仍在推出新层次并需要原始 receipts。

## ★ 怎么实现（方法、命令、参数、阈值）

**实现结构**（`README.md:28-41`）：

```text
cno_runtime/
├─ protocol.py    固定 JSON/状态/事件格式、canonical JSON、SHA256、退出码、异常   (15,155 B)
├─ checkpoint.py  3 slot 轮换、meta 九条校验、临时目录 + 原子替换、主体事件日志  (19,906 B)
├─ organism.py    主体：扫描恢复、静默重放、先输出后提交、fail-closed            (14,989 B)
└─ runner.py      测试器：init/run/kill/corrupt/extend/resume/verify/protocol-check/run-suite/verify-suite (39,647 B)
tests/  test_checkpoint.py（含 F1–F8 构造）/ test_recovery.py（强杀、幂等重启、crash 窗口、fail-closed、输入损坏）/ test_fault_injection.py（F1–F8 逐故障独立运行）
manifests/ b0_manifest.json（冻结的实验协议：kill 位置、故障集合、seed/重复次数）/ b0_receipt.json（由原始文件重算，**不由主体自报**）
work/runs/<suite>/seed<seed>/<run>/ = input.jsonl(只追加) · events.jsonl · output.jsonl(按 seq 去重) · organism_events.jsonl(START/CHECKPOINT_COMMITTED/CHECKPOINT_REJECTED/ROLLBACK/STOP) · final_state.json · checkpoints/slot_00X/ · run_meta.json · receipt.json(§13 规定 14 字段) · verify_detail.json
work/verify/ = B0_独立复核报告.md(16,084 B) · recompute.py(13,114 B) · report.py(23,057 B) · state_verify.py(15,240 B) · output_verify.py(4,298 B) · crosscheck.py(8,406 B) · recompute_raw.json(908,974 B) · state_verify.json(42,888 B) · crosscheck.json(5,085 B)
```

**实现约定（供审计，逐条都是 B0 判据的机制来源）**（`:88-97`）：

- 输出**先 fsync** 再更新状态再写 checkpoint；恢复时对 `output` 已有 seq 的事件**只做状态重放、不重复输出**（exactly-once 的机制）。
- 启动**不读"最新文件名"**，只按内容校验全部 slot；坏 slot 必须写出 `CHECKPOINT_REJECTED` 并带具体 reason。
- 有效 slot 之间的 `event_seq` 必须**严格递增**，用来识别"旧状态贴上更大代数"的一致性篡改。
- 覆盖最旧 slot 时先写 `.slot.tmp`、**双 fsync、重读验证**，再把旧目录**原子挪**为 `.slot.old`、换入新目录、最后删除旧目录。
- 新主体诞生必须由宿主 `init` 写下的 `genesis_intent.json` **授权**；否则缺 slot 一律**退出 41，不伪造默认状态**。
- 状态里 `generation` 固定为 0（为后续复制预留），提交代数记在 slot 的 `meta.generation`。
- `CNO_STEP_DELAY_MS` / `CNO_KILL_WINDOW=after_output` 是**唯一为故障注入存在的挂钩**：只在事件之间停一下，默认 0，不改变状态语义。

## ★ 完成了什么（状态 + 可复算读数）

**最近一次结果（README:69-82 逐字）**：

```text
pytest: 60 passed
B0b: 18/18 PASS   (kill_after_seq = 1,2,5,11,17,29 × seed 0,1,2)
B0d: 24/24 PASS   (payload,meta_hash,truncate,delete_meta,delete_payload,identity,event_seq,delete_all × seed 0,1,2)
duplicate_output: 0
missing_output: 0
no_valid_checkpoint_fail_closed: PASS
gate::distinct_seeds: PASS   gate::process_kill_runs: PASS   gate::all_kill_positions_covered: PASS
B0: PASS
```

> 口径说明（2026-12-18 读取 `manifests/b0_receipt.json`）：`b0b.passed=72, total=72`，`per_kill` 六个 kill 位置各 `12/12` 检查（= 3 seeds × 4 检查），即 README 的 **18/18 runs**；`b0d` 8 类故障×3 seed=`24/24`；`process_runs=102`、`duplicate_output=0`、`missing_output=0`、`no_valid_checkpoint_fail_closed="PASS"`、`gates` 全 ok。两者不矛盾，是新旧粒度。

**关键一句（防"杀在提交之后碰巧通过"）**（`:84-86`）：**18 个强杀 run 全部命中"output 已 fsync、state/checkpoint 未提交"窗口** —— 每个 run 的 `organism_events.jsonl` 都有一条 `REPLAY events=1` ⇒ **exactly-once 是被真正验证的，不是杀在提交之后碰巧通过。**

**codebase-memory-mcp 对该仓的实测读数（本卡实跑，2026-11-01）**：

```yaml
code_index:
  repo: "D:/嵌合"
  project_id: "D-e5b58ce59088"
  indexed_at: "2026-11-01"
```

> ⚠️ **`code_index` 是线索，不是事实。** 取用前先用 `cli list_projects` 核验该 `project_id` 是否仍然存在；`indexed_at` 是有效期，过期即不可信。**绝不要把 project_id 当成恒真的东西写进卡片当结论。**

- 索引两次读数**不同**（同一仓、同一天）：`nodes 686 / edges 1402`（首次）→ `nodes 691 / edges 1407`（本卡复跑）⇒ **索引是可漂移的运行时产物**，不是仓库的事实层。
- 排除规则（复跑输出）：`excluded.dirs = [".git", ".pytest_cache", "work/runs", "work/verify", "tests/__pycache__"]`，`count: 6, truncated: true`，`status: indexed`。与该仓 `.gitignore`（`.venv/`、`__pycache__/`、`.pytest_cache/`、`work/runs/`、`work/verify/`、…）一致。
- `get_architecture --aspects overview`：node_labels 12 种（Variable 327 / Section 149 / Function 122 / File 20 / Module 20 / Method 19 / Class 18 / Folder 4 / Decorator 3 / EnvVar 2 / Branch 1 / Project 1）；edge_types 19 种（Top：DEFINES 739、CALLS 264、USAGE 189、WRITES 58、SEMANTICALLY_RELATED 24、CONTAINS_FILE 20、CONFIGURES 19、TESTS 15、DEFINES_METHOD 14、IMPORTS 13、RAISES 11、CALL_REFERENCE 10、DECORATES 10、INHERITS 5）；entry_points 2 个（`cno_runtime/organism.py: main`、`cno_runtime/runner.py: main`）；hotspots 前三 `builtins.len` fan_in 24、`builtins.print` 14、`cno_runtime.runner._run_id` 9；clusters 9 个（最大 29 成员，cohesion 0.7231）。**注意：标签种类与总量随索引版本漂移，引用时带日期。**
- `trace_path --project D-e5b58ce59088 --function-name save_checkpoint --direction both --depth 2`：`callees_total: 29`、`callers_total: 0`；hop=1 的直接调用者含 `_pick_target_slot`、`build_meta`、`rotate_slots`、`list_slot_dirs`，hop=2 含 `validate_slot`、`canonical_json_bytes`、`sha256_hex`、`is_int` ⇒ 一次查询就回答"谁调用我、我又被谁调用"（`callers_total: 0` 是真读数，说明该函数没有被仓内其它函数调用，只被 runner/入口侧使用）。

## 坑与教训

1. **危险开关（绝不能在真实项目上开）**：`index_repository --persistence` **默认 false**（写索引只进工具自己的库，不写被索引的仓库）；设为 **true 会在被索引的仓库里写 `.codebase-memory/graph.db.zst`** —— 对用户的真实项目属于**写盘**。本卡所有索引读数都是用默认（false）跑出来的。
2. **索引 id 写进文档就会漂移**：小梦2 `AGENTS.md:49` 写死的 `C-AI-e5b08fe6a2a62` 实测已经不存在（`list_projects` 初始 0）⇒ 见 `exp-ext-code-memory-index-id-stale`（见 kb-framework 仓）。
3. **"杀在提交之后"是这类验收最容易自欺的失败模式**：B0 用"每个 run 必须有 `REPLAY events=1`"把这条堵掉 —— 这是可复用的验收设计（`README.md:84-86`）。
4. **receipt 必须由原始文件重算，不由主体自报**（`:40`）—— 主体自己写的最终状态不能当证据。

## 待办 / 可清理项

- 本卡 2026-12-18 实测：`work/` **7,451 文件 / 43,128,223 B**，其下 `c1` 203 文件 30.7 MB、`verify` 4,475 文件 5.0 MB、`u` 222 文件 2.7 MB、`runs` 1,512 文件 1.3 MB、`b2` 755 文件 0.7 MB 等；整个项目 7,955 文件 / 45,511,926 B。2026-11-04 新增的 layers 原始 run 树未复制 ⇒ **继续 keep，不要按旧卡“只有 B0”清理**。
- 已复制 2026-11-04 时点的 docs/receipts/manifests 到 `code/ext-hem/status_20261104/`（55 文件 / 532,343 B），B0 的 15 个文件仍在 `code/ext-hem/` 顶层。`work/` 原始 run 树（7,400+ 文件）未随本仓发布，完整证据留在私有库；本仓保留代码、文档、回执与独立复核报告。
- `work/verify/recompute_raw.json`（909 KB）是重算的原始中间件，**不要当重复数据清理**：它是"从原始文件重算"的凭据本体。

## ★ 原理（它为什么这么做 / 机制是什么）

**自维持先于一切能力**：B0 只验证两件事 —— 强杀后能从自身持久状态恢复、状态被破坏后能自检测并回滚；正确性靠"输出先 fsync → 再改状态 → 再写 checkpoint"的顺序 + "恢复时只重放状态、不重复输出"，并用"3 slot 内容校验（不信任文件名）+ event_seq 严格递增"挡住一致篡改。

## ★ 参考了什么

- **本仓方案书与口径修订**：`D:/嵌合/docs/` 下的 `B0方案书.md`、`T1理论关卡.md`、`T1-G4.1口径修订.md`、`实现注记.md`、`工作流程.md`、`B2群体主脑方案.md`（`D:/嵌合/README.md:24` 指定方案书为详细执行文档；实现细节在 `实现注记.md`）。
- **上游母项目**：`D:/智能涌现`（M6 世界）—— 但本仓**明确声明不依赖它**（`README.md:3`、`:12-20`）。
- **契约常量（自持）**：`D:/嵌合/README.md:40` 的 receipt 14 字段（§13 规定）、`manifests/b0_manifest.json`（冻结实验协议：kill 位置、故障集合、seed/重复次数）。
- **论文/外部仓库**：**未记录**。
