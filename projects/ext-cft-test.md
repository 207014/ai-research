---
id: proj-ext-cft-test
title: D:\cft_test——幻梦 的复制体续训验收目录（2026-11-05，20 文件 7.91 MB）
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: 'D:\cft_test 是 D:\幻梦 验收复制体（20 文件 / 7,914,081 B）：receipt 记 selection_rule 因 machine_fuel=64 < 需 116 指令失败，phase1_stop=error、phase2 跳过、main_subject_unchanged=True；20 文件已全量入 code/ext-cft-test。'
tags: [幻梦, 验收, 复制体, 存档, 回执, cft_test]
source_paths:
  - D:/cft_test
  - D:/cft_test/acceptance_receipt_20261105.json
  - D:/cft_test/acceptance_run.log
  - D:/cft_test/run_acceptance.py
  - D:/cft_test/training_progress.json
  - D:/cft_test/training.jsonl
  - D:/cft_test/checkpoint_000000013251.json
  - D:/cft_test/artifacts
  - D:/cft_test/journal
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 4
  notes: "读 acceptance_receipt_20261105.json 的字段（kind/replica/subject/selection_rule_error/root_cause/phase1_stop/phase2_stop/main_subject_unchanged 等）、读 acceptance_run.log 头 30 + 尾 15 行与 training_progress.json 头 10 行、读 run_acceptance.py 头 25 行；**未读** 6,384,678 B 的 checkpoint 全文与 training.jsonl 全量、journal 13 份正文。"
deletion_readiness: partial
what_would_be_lost: "已全量逐字入 code/ext-cft-test（20 文件 / 7,914,081 B，含 artifacts/rewrite_000000011628_7e17d30bf5d1c4d9.json 427,937 B、journal 13 份 512,352 B、checkpoint 6,384,678 B、training.jsonl 563,201 B、run_acceptance.py 14,718 B、acceptance_receipt_20261105.json 4,539 B、acceptance_run.log 4,035 B、training_progress.json 2,621 B）。内容已全量复制；因本轮 read_level=partial（仅读关键片段，未逐份读），按 SCHEMA 不判 ready。若删原目录，除物理位置外没有已知损失（内容在 code）。"
material_only: false
reproduce: |
  1) 本目录是 D:\幻梦 的验收复制体快照；重跑：在 D:\幻梦 中执行 `python work\acceptance_replica_20261105\run_acceptance.py`（脚本头部：复制体从 checkpoint 恢复，跑 8 节课、保存、再恢复、再跑 8 节，前后校验主主体 original file digest 不变）；本文件是 2026-11-05 的已跑版本。
  2) 复算验收结论（只读）：读 acceptance_receipt_20261105.json 的 `selection_rule_executable`（False）、`selection_rule_error`（"selection rule did not complete in its authorized quantum"）、`selection_rule_root_cause`（"Rule needs 116 instructions but config.machine_fuel=64…commit 9a9ed1f reverted to 64…"）、`phase1_stop`=error、`phase2_stop`=skipped、`main_subject_unchanged`=True。
  3) 复算大小：`Get-ChildItem D:\cft_test -Recurse -File -Force | Measure-Object Length -Sum` → 20 文件 / 7,914,081 B；`Get-FileHash` 校验存档见 receipt 的 original_subject_files（17 个摘要）。
  4) 不要在本目录重跑并覆盖原始证据——如需重跑，复制到新目录（这是验收复制体，不是正式主体）。
relations:
  - type: derived_from
    target: proj-ext-mind-dream
    evidence: "acceptance_receipt_20261105.json 顶层：kind=replica_continuation_acceptance，replica=D:\\幻梦\\work\\acceptance_replica_20261105，project_root=D:\\幻梦；cft_test 内容与 acceptance_replica_20261105 的 17 个同名文件同大小（本轮对拍）"
  - type: evidence_for
    target: proj-ext-mind-dream
    evidence: "acceptance_receipt_20261105.json 的 selection_rule_root_cause 记录：『Rule needs 116 instructions but config.machine_fuel=64. Rule was accepted under a prior code version with fuel=256; commit 9a9ed1f reverted to 64. This is a pre-existing defect…』"
salvaged_code:
  - code/ext-cft-test/acceptance_receipt_20261105.json
  - code/ext-cft-test/acceptance_run.log
  - code/ext-cft-test/artifacts/rewrite_000000011628_7e17d30bf5d1c4d9.json
  - code/ext-cft-test/checkpoint_000000013251.json
  - code/ext-cft-test/journal/transaction_0000000000008833.json
  - code/ext-cft-test/journal/transaction_0000000000008834.json
  - code/ext-cft-test/journal/transaction_0000000000008835.json
  - code/ext-cft-test/journal/transaction_0000000000008836.json
  - code/ext-cft-test/journal/transaction_0000000000008837.json
  - code/ext-cft-test/journal/transaction_0000000000008838.json
  - code/ext-cft-test/journal/transaction_0000000000008839.json
  - code/ext-cft-test/journal/transaction_0000000000008840.json
  - code/ext-cft-test/journal/transaction_0000000000008841.json
  - code/ext-cft-test/journal/transaction_0000000000008842.json
  - code/ext-cft-test/journal/transaction_0000000000008843.json
  - code/ext-cft-test/journal/transaction_0000000000008844.json
  - code/ext-cft-test/journal/transaction_0000000000008845.json
  - code/ext-cft-test/run_acceptance.py
  - code/ext-cft-test/training.jsonl
  - code/ext-cft-test/training_progress.json

---

## 是什么

`D:\cft_test` 是 **D:\幻梦 的 `replica_continuation_acceptance` 验收复制体**（2026-11-05），实测 **20 文件 / 7,914,081 B / 2 目录**：

| 项 | 字节 |
|---|---:|
| `checkpoint_000000013251.json` | 6,384,678 |
| `training.jsonl` | 563,201 |
| `training_progress.json` | 2,621 |
| `acceptance_receipt_20261105.json` | 4,539 |
| `acceptance_run.log` | 4,035 |
| `run_acceptance.py` | 14,718 |
| `artifacts/rewrite_000000011628_7e17d30bf5d1c4d9.json` | 427,937 |
| `journal/transaction_*.json` × 13 | 512,352（合计） |

**验收回执的关键值**（`acceptance_receipt_20261105.json`，已逐字入 `code/ext-cft-test/acceptance_receipt_20261105.json`）：

- `kind` = `replica_continuation_acceptance`；`replica` = `D:\幻梦\work\acceptance_replica_20261105`；`subject` = `D:\幻梦\work\character_subject`；`project_root` = `D:\幻梦`。
- `replica_identical_at_start` = **False**；`replica_differing_files` 1 项。
- `selection_rule_executable` = **False**；`selection_rule_error` = `selection rule did not complete in its authorized quantum`。
- `selection_rule_root_cause` = `Rule needs 116 instructions but config.machine_fuel=64. Rule was accepted under a prior code version with fuel=256; commit 9a9ed1f reverted to 64. This is a pre-existing defect, not caused by commits 175f366/018956a/b45eb28.`
- `phase1_stop` = `error`；`phase1_error` = 同上；`phase2_stop` = `skipped`；`phase2_rows` = 0；`main_subject_unchanged` = **True**。

## ★ 原理（它为什么这么做 / 机制是什么）

**验收复制体 = 不碰正式主体的续训演练**：`run_acceptance.py` 的文档串写「up to 16 lessons with mid-way save/restore」：从主主体快照恢复 → 跑 8 节课 → 保存 → 再从保存的 checkpoint 恢复 → 再跑 8 节课；每一步的快照（start/mid/after-restore/end）记入 receipt；并校验原主体文件摘要（`original_subject_files`，17 个文件）前后不变（`main_subject_unchanged`=True）。

本次在 `phase1` 就失败：**selection rule 需要 116 条指令，而 `config.machine_fuel=64`**——回执说这是历史回退（commit `9a9ed1f` 把 fuel 改到 64，旧代码版本曾给 256）与三个近期提交（`175f366/018956a/b45eb28`）无关。⇒ 续训没跑成。`acceptance_run.log` 还可看到别的失败消息（"External outcome is unknown; action will not be replayed"、"Course model excluded real evidence; do not hide this by reauthorizing"）⇒ 中途有多轮尝试。

## ★ 怎么实现（方法、命令、参数、阈值）

- 入口：`work/acceptance_replica_20261105/run_acceptance.py`（本目录有副本）。
- 读取证据：`acceptance_receipt_20261105.json` 的上述字段；`acceptance_run.log` 的 "Restored: step=…, seq=…" 与报错栈。
- 阈值：`config.machine_fuel=64` vs rule 116 指令（root cause 的定量）；`phase2_rows=0`；`main_subject_unchanged=True`。
- 复算：`Get-ChildItem D:\cft_test -Recurse -File -Force | Measure-Object Length -Sum` → 20 / 7,914,081；`Get-FileHash` 对比 receipt 的 `original_subject_files`。
- 本轮未重跑验收。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 一手文件：`acceptance_receipt_20261105.json`、`acceptance_run.log`、`training_progress.json`（kind `actual_teaching`，rule `absent=-1; emitted=correct_bits/4-1`，status `paused`）。
- 所属 `D:\幻梦` 的文档：`docs/FORGETTING_CONTRACT.md`、`docs/SEED_CORE_SPEC.md` 等（见 `proj-ext-mind-dream`）；本轮未逐篇读。
- 无外部论文/URL 记录。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**验收失败现场留档**（2026-11-05；非活跃）。
- 读数：20 文件 / 7,914,081 B；`selection_rule_executable=False`；`phase1_stop=error`；`phase2_stop=skipped`；`main_subject_unchanged=True`；`original_subject_file_count` 见 receipt（17）。
- **无能力提升读数**（失败）。

## 到哪一步（事实层）

- 与 `D:\work_backup_4417\acceptance_replica_20261105`（34 文件 / 7.9 MB）对比：有 17 个同名文件，17 个同名里内容相同 17？本轮 `Count/Size` 对拍显示 cft_test 的 20 文件与 work_backup 的 acceptance_replica 部分同名同大小；replica 副本后来被继续运行过（training_progress 等不同）⇒ 详看两卡。
- 本卡 20 文件已全量复制进 `code/ext-cft-test/`（逐字）。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

内容已在 code；要重跑看 `run_acceptance.py`（依赖 `D:\幻梦/mind_seed`、`scripts/teach.py`）。注意其错误并非靠重跑解决：root cause 已写清 `machine_fuel=64` vs 116 指令 ⇒ 修复需要改 `config.machine_fuel` 或 rule（**本轮未改**）。

## 关键代码

```python
# run_acceptance.py 头部（14,718 B 全文在 code/ext-cft-test/run_acceptance.py）
"""Replica continuation acceptance: up to 16 lessons with mid-way save/restore.
Verifies ... 1. Restored from checkpoint (no new-subject fallback allowed)
2. Continued for 8 lessons with real learning 3. Saved to checkpoint ...
"""
PROJECT = HERE.parent.parent  # D:\幻梦
REPLICA = HERE
SUBJECT = PROJECT / "work" / "character_subject"
```

## 坑与教训

1. **复制体必须与主主体隔离**：receipt 的 `main_subject_unchanged=True` 是必须的断言——重跑验收前务必确认。
2. **不是所有失败都来自最近提交**：root cause 已明确 `machine_fuel=64` 是旧代码回退造成（`9a9ed1f`），三个近期提交被排除。
3. **日志有编码损坏**：`acceptance_run.log` 的 `D:\通用智能����` 是控制台 GBK 目录名的乱码（原路径 D:\幻梦）；读时不要误当另一个盘符。
4. **cft_test 与 work_backup_4417 的 acceptance_replica 并非同一时刻**：`work_backup_4417` 的是 34 文件的备份（7.9 MB）；两者有重合但不同；不要相互覆盖。

## 待办 / 可清理项

- 20 文件已全量入 `code/ext-cft-test/`；`read_level` 仍 partial（未逐份读）⇒ `deletion_readiness: partial`。要判 ready，需要把 checkpoint/journal 读清 or 确认"全量复制"在人工审计下成立。
- 可清理候选（仅 7.9 MB）：若 `proj-ext-mind-dream` 的归档已承接，可删原目录；**本轮不建议**（未全读）。
