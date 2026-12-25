---
id: proj-ext-scratch-cni
title: C:\scratch\cni-x-proto——CNI-X 原型工作区：44 份测试输出 + 23 个合同测试 + prod-l3 记忆库（9.81 MB）
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: '实测 89 文件 / 9,809,994 B：CNI-X 原型。44 个任务/AB JSON、23 个合同测试、night.py、8 个 SQLite 记忆库（prod-l3.db 9,011,200 B）。night 4 题 3 VERIFIED / 1 FAILED。79 文本文件 624,600 B 入 code，DB 未入。'
tags: [CNI-X, 原型, 测试, 记忆库, sqlite, cni, scratch]
source_paths:
  - C:/scratch
  - C:/scratch/cni-x-proto
  - C:/scratch/cni-x-proto/memory
  - C:/scratch/cni-x-proto/tests
  - C:/scratch/cni-x-proto/night.py
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 7
  notes: "清点 89 文件 / 9,809,994 B（top44=586,708 / tests23=24,046 / memory8=9,179,961 / __pycache__14=19,279）；读 tests/test_canonical.py 全、night.py 全 3 段、night-log.jsonl 全 8 行、prod-l2.db.induce.json、teacher.jsonl 头 5 行；用 python 读 prod-l3.db 头（SQLite 4096 B page × 2200）+ 表名（schemas/fact_edges/fact_use/facts_fts/facts）；**未读** 其余 22 个 test_*.py、44 个 JSON 结果、7 个其他 DB。"
deletion_readiness: partial
what_would_be_lost: "已逐字入 code/ext-scratch-cni：79 文件 / 624,600 B = 44 个顶层 JSON/JSONL/PY + tests/23 个 + tests 外 2 个 py 等（不含 memory/*.db 与 __pycache__）。**未入 code**：memory/ 的 8 文件 / 9,179,961 B——其中 `prod-l3.db` 9,011,200 B 被 C:/bendiAI 的 `docs/总计划表.md:360` 记为『记忆库 … SQLite；facts 表 + FTS；task_id 存项目标签』的**当前记忆库**，另有 corpus2.db 86,016、verify.db 45,056、l2-active.db/l2.db/prod-l2.db 各 12,288、prod-l2.db.induce.json 28、prod-l3.db.verify.db.teacher.jsonl 797。若删原目录又没重取，会丢这组库（记忆内容本身是用户数据，不能保证重建）。"
material_only: true
reproduce: |
  1) 名称与用途：C:/bendiAI/docs/总计划表.md:360 把 `C:/scratch/cni-x-proto/memory/prod-l3.db` 记为记忆库（SQLite；facts 表 + FTS；task_id 存项目标签 `proj:<路径>`）。→ 该 DB 是活数据，不要当普通缓存删；如需重建记忆，要靠 bendiAI 的 memory_ingest（`tools/memory_ingest.py`）扫 Harness 会话重新蒸馏——本轮未验证。
  2) `night.py`（全 44 行）是夜间 CNI-X 任务：`sys.executable -u tools/do_task.py <task-text> --verify-cmd "python C:/scratch/cni-x-proto/tests/<gate>.py {code_file}" --memory .../memory/prod-l3.db --l2 .../memory/prod-l2.db --auto-induce --out <tid>.json`，cwd=C:/bendiAI；起 `C:/bendiAI/build/llama/bin/Release/llama-server.exe -m D:/models/small/Qwen3-4B-Q6_K.gguf -ngl 99 -t 4 -c 16384 --host 127.0.0.1 --port 18081 --parallel 1`，等 `/v1/models` 最多 240 s。
  3) 四题：night-causal（link_cause）、night-ranges（check_scores 区间校验）、night-seqgap（find_gaps）、night-leases（run_leases 租约）；各自的 gate= tests/<name>.py；从 night-log.jsonl 的 verdict（causal/ranges/seqgap VERIFIED，leases FAILED）可复算。
  4) 合同测试为纯 stdlib：`python C:\scratch\cni-x-proto\tests\test_canonical.py <candidate.py>` 之类（do_task 会 exec 候选模块）；本轮未重跑。
  5) 记忆库表（从 db 的 SQL 字节看）：schemas、fact_edges、fact_use、facts_fts、sqlite_sequence、facts；页大小 4096，共 2200 页 → 9,011,200 B。
cleanup_candidate: false
references:
  - "C:/scratch/cni-x-proto/night.py:1-44（do_task 调用与四题提示）"
  - "C:/scratch/cni-x-proto/night-log.jsonl（4 题：causal/ranges/seqgap VERIFIED；leases FAILED）"
  - "C:/scratch/cni-x-proto/tests/test_canonical.py:1-26（canonical JSON 合同：排序、RFC3339 UTC、拒 NaN、UTF-8）"
  - "C:/bendiAI/docs/总计划表.md:360（记忆库 prod-l3.db 的当前用途）"
  - "C:/权重研究/../ 无；projects/ws-cni-prompt-kit、ach-ws-cni-p0-03-local-model-acceptance（同一 CNI-X 线）"
relations:
  - type: evidence_for
    target: proj-ext-bendi-ai
    evidence: "C:/bendiAI/docs/总计划表.md:360 把 C:/scratch/cni-x-proto/memory/prod-l3.db 列为现行记忆库：『SQLite；facts 表 + FTS；task_id 存项目标签 proj:<路径>』（该文档在 code/ext-bendi-ai/docs/总计划表.md）"
  - type: depends_on
    target: proj-ext-bendi-ai
    evidence: "night.py:2-3 写 R='C:/bendiAI'，cwd=R 调 tools/do_task.py；memory DB 路径也在本目录 → 它是 bendiAI 的外挂测试工作区"
  - type: evidence_for
    target: proj-ws-cni-prompt-kit
    evidence: "同属 CNI-X：night.py 的 tasks 给的是 test_* 合同 gate，测试文件与 CNI-X 的 event/contract 口径同名（canonical/causal/leases/seqgap…）"
salvaged_code:
  - code/ext-scratch-cni/ab-off-append_event.json
  - code/ext-scratch-cni/ab-off-canonical.json
  - code/ext-scratch-cni/ab-off-fencing.json
  - code/ext-scratch-cni/ab-on-append_event.json
  - code/ext-scratch-cni/ab-on-canonical.json
  - code/ext-scratch-cni/ab-on-fencing.json
  - code/ext-scratch-cni/ab-schema-results.json
  - code/ext-scratch-cni/fail-duration.json
  - code/ext-scratch-cni/fence-1000.json
  - code/ext-scratch-cni/fence-reg.json
  - code/ext-scratch-cni/hard-comp.json
  - code/ext-scratch-cni/hard-comp2.json
  - code/ext-scratch-cni/hard-dt.json
  - code/ext-scratch-cni/hard-dt2.json
  - code/ext-scratch-cni/hard-dt3.json
  - code/ext-scratch-cni/hard-mat.json
  - code/ext-scratch-cni/hard-snap.json
  - code/ext-scratch-cni/mbpp-verified.json
  - code/ext-scratch-cni/night-causal.json
  - code/ext-scratch-cni/night-leases.json
  - code/ext-scratch-cni/night-log.jsonl
  - code/ext-scratch-cni/night-ranges.json
  - code/ext-scratch-cni/night-seqgap.json
  - code/ext-scratch-cni/night.py
  - code/ext-scratch-cni/ref_canonical.py
  - code/ext-scratch-cni/task1.json
  - code/ext-scratch-cni/task10.json
  - code/ext-scratch-cni/task11.json
  - code/ext-scratch-cni/task12.json
  - code/ext-scratch-cni/task13.json
  - code/ext-scratch-cni/task14.json
  - code/ext-scratch-cni/task1p1.json
  - code/ext-scratch-cni/task2.json
  - code/ext-scratch-cni/task3-corpus.json
  - code/ext-scratch-cni/task3-empty.json
  - code/ext-scratch-cni/task4.json
  - code/ext-scratch-cni/task5.json
  - code/ext-scratch-cni/task6.json
  - code/ext-scratch-cni/task7.json
  - code/ext-scratch-cni/task8.json
  - code/ext-scratch-cni/task9.json
  - code/ext-scratch-cni/tests/test_allowlist.py
  - code/ext-scratch-cni/tests/test_anchor.py
  - code/ext-scratch-cni/tests/test_append_event.py
  - code/ext-scratch-cni/tests/test_batch.py
  - code/ext-scratch-cni/tests/test_blob.py
  - code/ext-scratch-cni/tests/test_canonical.py
  - code/ext-scratch-cni/tests/test_causal.py
  - code/ext-scratch-cni/tests/test_chain.py
  - code/ext-scratch-cni/tests/test_compose.py
  - code/ext-scratch-cni/tests/test_deepmerge.py
  - code/ext-scratch-cni/tests/test_dtparse.py
  - code/ext-scratch-cni/tests/test_fencing.py
  - code/ext-scratch-cni/tests/test_idemkey.py
  - code/ext-scratch-cni/tests/test_journal.py
  - code/ext-scratch-cni/tests/test_leases.py
  - code/ext-scratch-cni/tests/test_materialize.py
  - code/ext-scratch-cni/tests/test_paycheck.py
  - code/ext-scratch-cni/tests/test_ranges.py
  - code/ext-scratch-cni/tests/test_record.py
  - code/ext-scratch-cni/tests/test_replay.py
  - code/ext-scratch-cni/tests/test_seqcheck.py
  - code/ext-scratch-cni/tests/test_seqgap.py
  - code/ext-scratch-cni/tests/test_snapshot.py
  - code/ext-scratch-cni/trial-fence-1.json
  - code/ext-scratch-cni/trial-fence-2.json
  - code/ext-scratch-cni/trial-fence-3.json

---

## 是什么

`C:\scratch` 下只有 `cni-x-proto/`，是一个 **CNI-X 原型工作区**：实测 **89 文件 / 9,809,994 B / 5 目录**。

| 部分 | 计数 | 字节 | 内容 |
|---|---:|---:|---|
| 顶层 44 文件 | 44 | 586,708 | `ab-*`、`task1..14.json`、`hard-*.json`、`night-*.json`、`night.py`、`ref_canonical.py`、`mbpp-verified.json`(509,630 B) 等测试/AB 结果 |
| `tests/` | 23 | 24,046 | `test_canonical.py`、`test_causal.py`、`test_ranges.py`、`test_seqgap.py`、`test_leases.py`、`test_replay.py`、`test_snapshot.py`、`test_fencing.py`、`test_journal.py` 等 23 个合同测试 |
| `memory/` | 8 | 9,179,961 | 8 个 SQLite DB：`prod-l3.db` **9,011,200**（页 4096 × 2200；表 schemas/fact_edges/fact_use/facts_fts/facts）、corpus2.db 86,016、verify.db 45,056、l2-active.db / l2.db / prod-l2.db 各 12,288、`prod-l2.db.induce.json` 28、`prod-l3.db.verify.db.teacher.jsonl` 797 |
| `__pycache__/` | 14 | 19,279 | 缓存（可删） |

`night-log.jsonl`：`night-start` → `server-pid 45532` → night-causal VERIFIED（rounds 1, hints 1, persisted [16]）→ night-ranges VERIFIED（1,1,[17]）→ night-seqgap VERIFIED（4,4,[18]）→ night-leases **FAILED**（4,4,[]）→ `server-stopped` → `night-done`。

## ★ 原理（它为什么这么做 / 机制是什么）

- **CNI-X 的合同测试是“可执行规范”**：比如 `test_canonical.py` 直接以 `exec(compile(...))` 载入候选模块，断言 canonical(obj) 返回 bytes：键排序、嵌套排序、list 保序、UTC RFC3339 归一、整数不带小数点、NaN/Inf 必须抛错、UTF-8 中文 —— 每条都是对“canonical JSON”合同的硬验收（该文件 26 行，本轮读过）。
- **夜间自动评测**：`night.py` 先用本地 `Qwen3-4B-Q6_K.gguf` 起 llama-server（端口 18081，16K ctx），再对 4 道任务调 `C:/bendiAI/tools/do_task.py`（传 `--verify-cmd python tests/<gate>.py {code_file}` 与记忆库 `--memory prod-l3.db --l2 prod-l2.db --auto-induce`）；`do_task.py` 产出 `night-*.json`，日志 verdict 显示 3 过 1 败。**它把“出题-生成-自动验收-记忆写入”连成一夜流程**。
- **记忆库 = bendiAI 的当前 L3 记忆库**：`C:/bendiAI/docs/总计划表.md:360` 把 `C:/scratch/cni-x-proto/memory/prod-l3.db` 列为当前组件「记忆库」（SQLite；facts 表 + FTS；task_id 存 `proj:<路径>` 项目标签）。→ 改名/删除会断掉 bendiAI 的记忆 MCP。
- `prod-l2.db.induce.json` = `{"last_max_lesson_id": 1020}`；`prod-l3.db.verify.db.teacher.jsonl` 6 行 teacher-call 记录（模型 deepseek-teacher，prompt/completion tokens，时间戳 1790…）。

## ★ 怎么实现（方法、命令、参数、阈值）

- 夜间：`python C:\scratch\cni-x-proto\night.py`（脚本：`MM="C:/scratch/cni-x-proto"`、`R="C:/bendiAI"`；server `exe=...build/llama/bin/Release/llama-server.exe -m D:/models/small/Qwen3-4B-Q6_K.gguf -ngl 99 -t 4 -c 16384 --host 127.0.0.1 --port 18081 --parallel 1`；`wait_server(18081,240)`）。
- 每任务：`python -u tools/do_task.py <text> --verify-cmd "python <MM>/tests/<gate>.py {code_file}" --memory <MM>/memory/prod-l3.db --l2 <MM>/memory/prod-l2.db --auto-induce --out <MM>/<tid>.json`（`subprocess.run(cwd=R, timeout=1500)`）。
- 判据：verdict=`VERIFIED` 才进 persisted lesson id；否则 FAILED。
- 合同测试单项：`python tests/test_canonical.py <candidate.py>`（`sys.argv[1]` 是候选实现）。
- 复算：`(Get-ChildItem C:\scratch\cni-x-proto -Recurse -File -Force | Measure-Object Length -Sum)` → 89 / 9,809,994；`night-log.jsonl` 8 行。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 一手：`night.py`（4 题中文/英文 task prompt）、`tests/test_canonical.py`（合同）、`night-log.jsonl`（结果）、`memory/*.db`。
- `C:/bendiAI/docs/总计划表.md:360`（记忆库当前用途）。
- 相关卡：`proj-ws-cni-prompt-kit`、`ach-ws-cni-p0-03-local-model-acceptance`（同为 CNI-X 线；未读它们全文）。
- 无外部论文/URL。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**原型/历史数据**（文件 mtime 2026-10-03~10-04；当前 idle）。
- 读数：89 文件 / 9,809,994 B；tests 23；顶层 44；memory 8 / 9,179,961 B；prod-l3.db 9,011,200 B（4096×2200 页，6 张表名见上）；night 4 题 = 3 VERIFIED + 1 FAILED。
- 已入 `code/ext-scratch-cni`：**79 文件 / 624,600 B**（44 顶层 + 23 tests + …；不含 memory/*.db 与 __pycache__）。
- **无性能读数**（night 没测速度）。

## 到哪一步（事实层）

- `C:\scratch` 下只有 `cni-x-proto`（89 文件 / 5 目录）。
- 未重跑 night.py，未验证 do_task.py 是否还接受这套参数（它在 C:/bendiAI，见 `proj-ext-bendi-ai`）。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

- 测试/脚本/结果 JSON 已在 code；`memory/*.db` 未入。要重做需 `C:/bendiAI/tools/do_task.py` 与 `D:/models/small/Qwen3-4B-Q6_K.gguf`，以及这个 tests 目录当验证器。可从上面的命令重来。
- DB 若丢失：`total` 记忆内容不能从测试重建；要由 bendiAI 的 memory_ingest 再蒸馏（本轮未验证）。

## 关键代码

```python
# night.py 的任务表（前两条）
TASKS = [
  ("night-causal", "Write a Python module with one function link_cause(parent, new_id) ...", "test_causal.py"),
  ("night-ranges", "Write a Python module with one function check_scores(rec) ...", "test_ranges.py"),
  ("night-seqgap", "Write a Python module with one function find_gaps(events) ...", "test_seqgap.py"),
  ("night-leases", "Write a Python module with one function run_leases(stored, active, ops) ...", "test_leases.py"),
]
```

```python
# tests/test_canonical.py:1-26 的合同断言（节选）
assert canon({"b": 1, "a": 2}) == b'{"a":2,"b":1}', "keys sorted"
assert canon({"t": dt}) == b'{"t":"2026-01-02T03:04:05Z"}', "UTC RFC3339"
for bad in (float("inf"), float("-inf"), float("nan")):
    try: canon({"x": bad})
    except (ValueError, OverflowError): pass
    else: raise AssertionError("non-finite float must raise")
```

## 坑与教训

1. **`memory/prod-l3.db` 不是缓存**：bendiAI 的总计划表说它是当前记忆库；不能跟着 `cni-x-proto` 的其他测试文件一起清。
2. **`C:\scratch` 只有这一个目录** → 别把 `scratch` 当空的临时目录删。
3. **`night-log.jsonl` 4 题有 1 题 FAILED（leases）**：不要把 night 4 题说成全过。
4. **`night.py` 硬编码路径**：`C:/bendiAI`、`C:/scratch/cni-x-proto`、`D:/models/small/...` —— 换机要先改。
5. 测试里的 `exec()` 会跑候选文件；不要在不信任的输入上跑。

## 待办 / 可清理项

- 可清：`__pycache__/` 19,279 B。
- 不建议动 `memory/`（bendiAI 在用）；若要处置需 `proj-ext-bendi-ai` owner 决定。
- 未入 code 的 8 个 DB 已在本卡详列；`deletion_readiness: partial`。
