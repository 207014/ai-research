---
id: proj-ext-work-backup-4417
title: 'D:\work_backup_4417——幻梦 的 work 备份 + 8 个 probe（59 文件 15.9 MB）'
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: '实测 59 文件 / 15,887,897 B：幻梦 2026-11-05 的 work 备份——character_subject 17 文件（step 4875→4975）、acceptance_replica_20261105 34 文件、8 个 probe_*.py。43 文本文件 2.18 MB 已入 code；两个 6.38 MB checkpoint 未入。'
tags: [幻梦, 备份, 存档, 验收, probe, 证据]
source_paths:
  - D:/work_backup_4417
  - D:/work_backup_4417/character_subject
  - D:/work_backup_4417/acceptance_replica_20261105
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 3
  notes: "读 training_progress.json 头 25 行（before step 4875→after 4975）、acceptance_receipt 的关键字段、probe_cert.py 头 15 行；清点 59 文件/15,887,897 B（character_subject 17 文件 7,940,883 B、acceptance_replica 34 文件 7,937,922 B、8 个 probe 14,092 B）。未读 8 个 probe 全文、未读两个 6.38 MB checkpoint。"
deletion_readiness: partial
what_would_be_lost: "已逐字入 code/ext-work-backup-4417 的 43 文件 / 2,178,252 B：8 个 probe_*.py、两份 training_progress.json、两份 training.jsonl、run_acceptance.py、acceptance_receipt_20261105.json、artifacts/journal（29 文件 967,833 B）。**未入 code**：character_subject/checkpoint_000000013251.json 6,384,678 B 与 acceptance_replica_20261105/checkpoint_000000013251.json 6,384,678 B（共 12.77 MB，是历史存档快照，不是代码）；若删原目录，失去的是这两份历史 checkpoint 的实体文件（同一天主存档已前进到后续 step，见 proj-ext-mind-dream）。"
material_only: false
reproduce: |
  1) 本备份是 D:/幻梦 的 work 目录在 2026-11-05 的快照：character_subject（training_progress before step 4875 → after 4975, sequence 12911→13256, core_digest 9cb374d0…、nodes 16 / edges 32）与 acceptance_replica_20261105（receipt 与 cft_test 的 receipt 同一 SHA-256 F51E49E7…）。
  2) 文本证据已在 code/ext-work-backup-4417；回读：`Get-ChildItem D:\work_backup_4417 -Recurse -File | Measure-Object Length -Sum` → 59 文件 / 15,887,897 B。
  3) 两份 checkpoint 不在 code：如需实体，从原目录复制；它们是 JSON 存档快照（step/sequence 见 training_progress）。
  4) 重跑任何东西前注意：D:/幻梦/README 的规则是唯一主体不重放旧档；本备份只做证据，不应当作正式主体覆盖。
references:
  - "D:/work_backup_4417/character_subject/training_progress.json（before step 4875, seq 12911; after step 4975, seq 13256）"
  - "D:/work_backup_4417/acceptance_replica_20261105/acceptance_receipt_20261105.json（kind=replica_continuation_acceptance; phase1_stop=error; main_subject_unchanged=True; SHA-256 F51E49E7874AEE34DFAA1163104E56923E8C1F55053DA8F30B164CEECD4C26C8）"
  - "D:/work_backup_4417/probe_cert.py:1-15（从 acceptance_replica_20261105 的 rewrite_000000011628…json 读 certificate）等 8 个 probe_*.py"
relations:
  - type: derived_from
    target: proj-ext-mind-dream
    evidence: "training_progress.json 的 before/after step 4875→4975 与 core_digest 9cb374d0… 对应 D:/幻梦 work 的历史点；目录内 probe_*.py 的头部 `from mind_seed.core import SeedCore` 等 import"
  - type: evidence_for
    target: proj-ext-cft-test
    evidence: "两目录的 acceptance_receipt_20261105.json 文件 SHA-256 同为 F51E49E7874AEE34DFAA1163104E56923E8C1F55053DA8F30B164CEECD4C26C8；acceptance_run.log 只在 cft_test"
salvaged_code:
  - code/ext-work-backup-4417/acceptance_replica_20261105/acceptance_receipt_20261105.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/artifacts/rewrite_000000011628_7e17d30bf5d1c4d9.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008833.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008834.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008835.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008836.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008837.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008838.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008839.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008840.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008841.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008842.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008843.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008844.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008845.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008846.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008847.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008848.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008849.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008850.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008851.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008852.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008853.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008854.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008855.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008856.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008857.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008858.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008859.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/journal/transaction_0000000000008860.json
  - code/ext-work-backup-4417/acceptance_replica_20261105/run_acceptance.py
  - code/ext-work-backup-4417/acceptance_replica_20261105/training.jsonl
  - code/ext-work-backup-4417/acceptance_replica_20261105/training_progress.json
  - code/ext-work-backup-4417/character_subject/training.jsonl
  - code/ext-work-backup-4417/character_subject/training_progress.json
  - code/ext-work-backup-4417/probe_binding.py
  - code/ext-work-backup-4417/probe_cert.py
  - code/ext-work-backup-4417/probe_rebind.py
  - code/ext-work-backup-4417/probe_rulecode.py
  - code/ext-work-backup-4417/probe_rules.py
  - code/ext-work-backup-4417/probe_subject.py
  - code/ext-work-backup-4417/probe_verify.py
  - code/ext-work-backup-4417/probe_witness.py

---

## 是什么

`D:\work_backup_4417` 是 **`D:\幻梦` 的 `work/` 备份**（2026-11-05），实测 **59 文件 / 15,887,897 B / 6 目录**：

| 子项 | 文件数 | 大小 | 说明 |
|---|---:|---:|---|
| `character_subject/` | 17 | 7,940,883 B | `checkpoint_000000013251.json` 6,384,678；`training_progress.json` 52,715；`training.jsonl` 563,201；`artifacts/`、`journal/` |
| `acceptance_replica_20261105/` | 34 | 7,937,922 B | 同 receipt（SHA 同 cft_test）、checkpoint 6,384,678、acceptance_run.log 4,035、run_acceptance.py 14,718、artifacts/journal 等 |
| 顶层 `probe_*.py` × 8 | 8 | ~14 KB | probe_binding / probe_cert / probe_rebind / probe_rulecode / probe_rules / probe_subject / probe_verify / probe_witness |
| 顶层合计 | 8 | 14,092 B | |

`training_progress.json` 的 `before`: step 4875 / sequence 12911 / core_digest `eaf31ff3…`；`after`: step 4975 / sequence 13256 / core_digest `9cb374d0…` / nodes 16 / edges 32（2026-11-05 当时的进度；主库现进度见 `proj-ext-mind-dream`，不同）。

## ★ 原理（它为什么这么做 / 机制是什么）

- **一份“工作区快照”**：2026-11-05 把 `work/character_subject` 与 `work/acceptance_replica_20261105` 打包留档，外加 8 个品牌 probe 脚本。它对应的是 幻梦 当时某个 step 点（step 4975 / seq 13256）。
- **probe 脚本在验证什么**：`probe_cert.py` 从 `acceptance_replica_20261105/artifacts/rewrite_000000011628_7e17d30bf5d1c4d9.json` 读 `certificate`，还原 `SeedRuntime` 后检查 `runtime.future`、`goal.history`、`core digest` 等——是**事故后的诊断探针**（该事故/缺陷的 root cause 见 `proj-ext-cft-test` 的 receipt：machine_fuel 64 vs 116 指令）。
- **与 cft_test 关系**：`acceptance_receipt_20261105.json` 同一 SHA-256（同一次验收回执）；但 `cft_test` 是验收目录后来又被跑过的状态（20 文件），而本备份的 `acceptance_replica_20261105/` 有 34 文件。两者内容有同有异，**不是同一份快照**（见 cft_test 卡）。

## ★ 怎么实现（方法、命令、参数、阈值）

- 复核：`Get-ChildItem D:\work_backup_4417 -Recurse -File -Force | Measure-Object Length -Sum` → 59 / 15,887,897。
- 复核 receipt：`(Get-FileHash D:\work_backup_4417\acceptance_replica_20261105\acceptance_receipt_20261105.json).Hash` → `F51E49E7…`，与 `D:\cft_test\acceptance_receipt_20261105.json` 相同。
- 读取进度：`character_subject\training_progress.json` → before/after 数字（见上）。
- **未跑 probe**（属 幻梦 研究线，重跑需在 D:\幻梦 环境里）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- `training_progress.json`、`acceptance_receipt_20261105.json`、8 个 probe_*.py（头部 import `mind_seed`、`work/acceptance_replica_20261105`）。
- 上游：`proj-ext-mind-dream`（D:\幻梦 的 README/AGENTS/docs/THEORY）。
- 无外部论文/URL。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**历史备份留档**（2026-11-05；未在使用）。
- 读数：**59 文件 / 15,887,897 B**；`character_subject` 17 / 7,940,883；`acceptance_replica_20261105` 34 / 7,937,922；8 probe；step after 4975 / seq 13256。
- 已入 `code/ext-work-backup-4417`：**43 文件 / 2,178,252 B**（不含两个 6.38 MB checkpoint）。
- **无能力读数**（备份不是成果）。

## 到哪一步（事实层）

- 与现 `D:\幻梦\work\character_subject` 对比：当前有 checkpoint_000000025976.json（17,914,457 B）等更新文件；本备份是旧 step 4975 的快照。`character_subject` 与现 main 的差异只在旧文件（旧 checkpoint/training_progress/training.jsonl 等），说明它确为旧版本快照。
- 两个 checkpoint 未入 code（见 `what_would_be_lost`）。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

- 代码/回执/日志/probe 已在 code；两个 checkpoint 仍只在原目录。
- 要重建：本目录不是自动生成的；只能用备份本身（或 D:\幻梦\work 的对应历史版本，若还在）。
- 本轮将文本类 43 文件逐字拷贝，未改原字节。

## 关键代码

```python
# probe_cert.py（8 个 probe 之一，头部）
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import sha256_json
R = pathlib.Path('work/acceptance_replica_20261105')
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=R)
rt.restore_latest()
art = json.loads((R/'artifacts'/'rewrite_000000011628_7e17d30bf5d1c4d9.json').read_text(encoding='utf-8'))
```

## 坑与教训

1. **同名 receipt 不一定同快照**：receipt 的 SHA 与 cft_test 一致（同一次验收），但两处 `training_progress.json` 字节不同、文件数 34 vs 20 —— 别把 work_backup 的 acceptance_replica 当 cft_test。
2. **两个 6.38 MB checkpoint 没入 code**：要完整恢复当时的 state 必须从原目录取；本卡 seg 已说明。
3. **别把旧备份当正式主体**：幻梦 的规则说唯一主体只从一个存档续；用备份覆盖会毁掉现状。

## 待办 / 可清理项

- 若想腾 15.9 MB：整个备份可删（文本在 code，两个 checkpoint 可另备份/丢弃——只丢旧 checkpoint）。**仅建议**；`deletion_readiness: partial` 因两个 checkpoint 未入 code。
- 未做：未读 8 个 probe 全文，未逐字对拍 checkpoint。
