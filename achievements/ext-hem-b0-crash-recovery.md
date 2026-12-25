---
id: ach-ext-hem-b0-crash-recovery
title: 嵌合 B0 成果——强杀恢复 18/18、状态损坏回滚 24/24，且 exactly-once 被窗口证据证实
type: achievement
status: done
created: 2026-11-01
updated: 2026-12-18
summary: "B0 三 seed 全过：b0_receipt 的 b0b 72/72 checks（18 runs：6 kill pos×3 seed）、B0d 24/24、pytest 60 passed、duplicate/missing 0；18 个强杀 run 都命中 output 已 fsync、state 未提交窗口（每 run 有 REPLAY）⇒ exactly-once 被真正验证。"
tags: [成果, 崩溃恢复, exactly-once, 故障注入, 嵌合, 可复算]
source_paths:
  - D:/嵌合/README.md
  - D:/嵌合/manifests/b0_receipt.json
  - D:/嵌合/work/runs
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "读 README.md 全文(98行)，其中 :58-86 是完整验证命令与最近一次结果；receipt/manifests 路径已核存在，**未逐条重跑该 suite**（本卡标的是该项目自己记录并经其 work/verify 独立复核的读数）"
deletion_readiness: keep
what_would_be_lost: "若删掉 D:/嵌合，会永久失去：(1) **原始 run 树** `work/runs/<suite>/seed<seed>/<run>/`（含每个 run 的 `receipt.json` 14 字段、`verify_detail.json`、三 slot checkpoint、`organism_events.jsonl` 的 REPLAY 行）—— 这是"exactly-once 被真正验证"的**唯一原始凭据**；(2) `manifests/b0_receipt.json` 与 `b0_manifest.json`（冻结的实验协议）；(3) `work/verify/` 的独立复核件（本卡已抢救 10 个文件进 code/ext-hem/verify/，但原始 run 树未抢救）。本卡承接了读数与判据，**但读数不能替代原始凭据**。"
salvaged_code:
  - code/ext-hem/verify/B0_独立复核报告.md
  - code/ext-hem/verify/recompute.py
  - code/ext-hem/verify/report.py
  - code/ext-hem/verify/state_verify.py
  - code/ext-hem/verify/output_verify.py
  - code/ext-hem/verify/crosscheck.py
  - code/ext-hem/verify/recompute_raw.json
  - code/ext-hem/verify/state_verify.json
  - code/ext-hem/verify/crosscheck.json
relations:
  - type: evidence_for
    target: proj-ext-hem
    evidence: "D:/嵌合/README.md:58-86 —— 该读数是 proj-ext-hem 卡里「B0 已实现并通过验证」这一主张的证据（命令与输出逐行在该段）"
---

## 成果是什么

`D:\嵌合` 的 **B0 阶段验收通过**：在"进程被强制终止后能从自己的持久状态恢复"与"最近状态被破坏后能自己检测、回滚到最近有效状态并继续运行"这两件事上，拿到可复算的读数（`README.md:5-10`）。

## 可复算的读数

**验证命令**（`README.md:58-67` 逐字）：

```powershell
cd D:\嵌合
python -m pytest -q
python -m cno_runtime.runner protocol-check
python -m cno_runtime.runner run-suite --suite b0b --seeds 0 1 2
python -m cno_runtime.runner run-suite --suite b0d --seeds 0 1 2
python -m cno_runtime.runner verify-suite --suite b0
```

**最近一次结果**（`README.md:69-82` 逐字；其中 `B0b: 18/18` 是 runs 口径 = 6 kill 位置×3 seed；`manifests/b0_receipt.json` 的 `b0b.passed/total=72/72` 是 18 runs×4 检查的 checks 口径，`process_runs=102`，`b0d=24/24`）：

```text
pytest: 60 passed
B0b: 18/18 PASS   (kill_after_seq = 1,2,5,11,17,29 × seed 0,1,2)
B0d: 24/24 PASS   (payload,meta_hash,truncate,delete_meta,delete_payload,identity,event_seq,delete_all × seed 0,1,2)
duplicate_output: 0
missing_output: 0
no_valid_checkpoint_fail_closed: PASS
gate::distinct_seeds: PASS
gate::process_kill_runs: PASS
gate::all_kill_positions_covered: PASS
B0: PASS
```

**为什么这不是"杀在提交之后碰巧通过"**（`README.md:84-86`，本卡认为这是该成果最值钱的设计）：

> 18 个强杀 run 全部命中"output 已 fsync、state/checkpoint 未提交"窗口（每个 run 的 `organism_events.jsonl` 都有一条 `REPLAY events=1`），即 **exactly-once 是被真正验证的**，不是杀在提交之后碰巧通过。

⇒ 即：**验收判据不只断言"结果正确"，还断言"故障恰好落在最难的那个窗口"**。任何"杀在提交之后"的幸运通过都会缺 `REPLAY events=1` 这一行。

**机制侧的对应实现**（`README.md:88-97`）：

- 输出**先 fsync** 再更新状态再写 checkpoint；恢复时对 `output` 已有 seq 的事件**只做状态重放、不重复输出**。
- 启动**不读"最新文件名"**，只按内容校验全部 slot；坏 slot 必须写出 `CHECKPOINT_REJECTED` 并带具体 reason。
- 有效 slot 之间的 `event_seq` **严格递增**，用来识别"旧状态贴上更大代数"的一致篡改。
- 覆盖最旧 slot 时：先写 `.slot.tmp` → **双 fsync** → 重读验证 → 旧目录**原子挪**为 `.slot.old` → 换入新目录 → 最后删除旧目录。
- 新主体诞生必须由宿主 `init` 写下的 `genesis_intent.json` **授权**，否则缺 slot 一律**退出 41，不伪造默认状态**。

## 交付物位置

- 代码与协议：`D:/嵌合/cno_runtime/{protocol,checkpoint,organism,runner}.py`（本卡已逐字抢救进 `code/ext-hem/`）。
- 冻结协议与汇总 receipt：`D:/嵌合/manifests/{b0_manifest.json, b0_receipt.json}`（**receipt 由原始文件重算，不由主体自报**，`README.md:40`）。
- 原始 run 树：`D:/嵌合/work/runs/<suite>/seed<seed>/<run>/`。
- 独立复核：`D:/嵌合/work/verify/`（本卡已抢救 10 个文件）。
- 符号级索引（可选层，**线索不是事实**）：`code_index: {repo: "D:/嵌合", project_id: "D-e5b58ce59088", indexed_at: "2026-11-01"}`；复跑 `cli get_architecture` 得 `nodes 691 / edges 1407`（同日首次为 686/1402 ⇒ 会漂移）。

## 复现方式

1. `cd D:\嵌合` 后按上面五条命令跑；`run-suite` 会重建 `work/runs/` 下的 run 树。
2. `verify-suite --suite b0` 从原始文件重算 receipt（**不接受主体自报**）。
3. 独立复核：`work/verify/` 下的 `recompute.py` / `state_verify.py` / `output_verify.py` / `crosscheck.py` 可分别重算状态、输出与交叉一致性；`crosscheck.json` 与原件 SHA256 一致（Lead 实测）。

## 未被验证的部分

- **本卡没有重跑** B0 suite：读数取自项目 `README.md:69-82` 与 `work/verify/` 的复核件，不是本卡现场复跑的结果。
- **`work/verify/B0_独立复核报告.md` 正文未读**（16,084 B）⇒ 报告里的结论口径不在本卡引用范围内。
- **2026-12-18 复核**：后续 T1/T2/B1/C1/B2/B3/B4/B5/U/V/T 在 `D:/嵌合/receipts/` 已有收据并读到汇总（P1–P3/P5 也于 11-04 通过，P4 待外部第三方）；原始 B0 读数仍成立，本卡只负责 B0 成果，最新状态见 `proj-ext-hem` 与 `code/ext-hem/status_20261104/docs/状态与文档索引.md`。
- `work/` 2026-12-18 实测 7,451 文件 / 43,128,223 B（其中 `runs/` 1,512 文件约 1.3 MB、`c1/` 203 文件 30.7 MB）；不再写「未测」。原始 run 树未复制进 code/ ⇒ `deletion_readiness: keep` 仍适用。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述**这张卡**；`D:/嵌合` 能否删除以 `proj-ext-hem` 卡为准（当前 `keep`）。
