---
id: proj-ext-droot-tmp
title: 'D:\tmp——幻梦 临时遗留（4 目录 + mut.py 等 3 文件，6 文件 247 KB）'
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: 'D:\tmp 是 幻梦 临时遗留：6 文件 / 247,002 B / 12 目录——3 个旧 checkpoint（63,878~103,800 B）、空 cft_test、mut.py（反馈证书负回归）、cn_sample.txt、sample_new.txt（pytest 失败列表）。6 文件已全量入 code/ext-droot-tmp。'
tags: [幻梦, 临时, 残留, checkpoint, 测试, d盘]
source_paths:
  - D:/tmp
  - D:/tmp/mut.py
  - D:/tmp/cn_sample.txt
  - D:/tmp/sample_new.txt
  - D:/tmp/general-intelligence_acceptance_20261104
  - D:/tmp/general-intelligence_cycle
  - D:/tmp/general-intelligence_diff
  - D:/tmp/cft_test
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 3
  notes: "清点 6 文件 / 247,002 B / 12 目录；读 mut.py 前 40 行（docstring）、cn_sample.txt 前 3 行、sample_new.txt 前 3 行；列 3 个 checkpoint 名与字节（63,878 / 63,878 / 103,800）与空目录 cft_test。未读 checkpoint JSON 内容。"
deletion_readiness: partial
what_would_be_lost: "6 文件全部逐字入 code/ext-droot-tmp（247,002 B）：3 个 通用智能 checkpoint JSON（general-intelligence_acceptance_20261104/checkpoint_000000000055.json 63,878；general-intelligence_cycle/同名 63,878；general-intelligence_diff/checkpoint_000000000016.json 103,800）、mut.py 12,786、cn_sample.txt 594、sample_new.txt 2,066。若删原目录，唯一仍有价值的是这 3 个 checkpoint 的原始字节（code 有副本）与目录位置；内容无失，但本轮 read_level=partial 不判 ready。"
material_only: true
reproduce: |
  1) `D:\tmp` 是 幻梦 研究线的临时目录（mut.py 的 import 是 `from mind_seed.core import CoreConfig, SeedCore` 等，与 `D:\幻梦` 同源）：`mut.py` 的 docstring 自述是『Test negative regression: feedback certificate rejects buffer_size expansion』——验证普通 feedback 证书会把 buffer_size 扩张判成 REPLAY_EVIDENCE_ONLY（不改变 core 状态）。
  2) 复跑 `mut.py`：在 D:\幻梦 环境（`mind_seed` 可 import）里 `python D:\tmp\mut.py`；本轮未跑。判据：负回归测试应拒绝 buffer_size 扩张。
  3) 3 个 checkpoint 是历史测试现场（general-intelligence_acceptance_20261104 / general-intelligence_cycle / general-intelligence_diff 目录，各含 artifacts/ journal/ 与 checkpoint JSON）；不是正式主体。
  4) 其余样本文件：cn_sample.txt（594 B，中文对话样例）、sample_new.txt（2,066 B，pytest FAILED 行）；仅作阅读材料。
  5) 想重得 `D:\tmp` 不需要——它是临时残留，删了不影响任何正式产物（只要 code 副本在）。
cleanup_candidate: true
cleanup_reason: "幻梦 的临时目录：3 个旧 checkpoint、空 cft_test 目录、负回归脚本与两个文本样本；6 文件全已入 code，无唯一知识；可删（仅 247 KB）。"
references:
  - "D:/tmp/mut.py:1-24（负回归测试 docstring：feedback certificate rejects buffer_size expansion；REPLAY_EVIDENCE_ONLY）"
  - "D:/tmp/cn_sample.txt（594 B，中文对话样例）"
  - "D:/tmp/sample_new.txt（2,066 B，pytest FAILED 列表）"
  - "D:/tmp/general-intelligence_acceptance_20261104/checkpoint_000000000055.json（63,878 B）等 3 个"
relations:
  - type: derived_from
    target: proj-ext-mind-dream
    evidence: "mut.py 头部 `from mind_seed.core import CoreConfig, SeedCore; from mind_seed.organ import ToySignalOrgan; from mind_seed.runtime import SeedRuntime`；三个目录名 general-intelligence_acceptance_20261104 / general-intelligence_cycle / general-intelligence_diff 对应 幻梦 的测试；sample_new.txt 内容是 seed/tests 的 FAILED 行"
salvaged_code:
  - code/ext-droot-tmp/ample_new.txt
  - code/ext-droot-tmp/gi_acceptance_20261104/checkpoint_000000000055.json
  - code/ext-droot-tmp/gi_cycle/checkpoint_000000000055.json
  - code/ext-droot-tmp/gi_diff/checkpoint_000000000016.json
  - code/ext-droot-tmp/n_sample.txt
  - code/ext-droot-tmp/ut.py

---

## 是什么

`D:\tmp` 是 **幻梦 的临时遗留目录**：实测 **6 文件 / 247,002 B / 12 目录**：

| 项 | 文件数 | 字节 |
|---|---:|---:|
| `general-intelligence_acceptance_20261104/checkpoint_000000000055.json` | 1 | 63,878 |
| `general-intelligence_cycle/checkpoint_000000000055.json` | 1 | 63,878 |
| `general-intelligence_diff/checkpoint_000000000016.json` | 1 | 103,800 |
| `cft_test/`（artifacts、journal） | 0 | 空目录 |
| `mut.py` | 1 | 12,786 |
| `cn_sample.txt` | 1 | 594 |
| `sample_new.txt` | 1 | 2,066 |

**`mut.py` 的 docstring**（读前 40 行）：`Test negative regression: feedback certificate rejects buffer_size expansion` —— 验证普通 feedback 证书把 buffer_size 扩张判为 REPLAY_EVIDENCE_ONLY（不是 INVALID_CERTIFICATE），runtime 的 core 状态不变；说明里还说起 `measure_action_error()` 用 `copy.deepcopy(runtime)` 做隔离（ToySignalOrgan 的纯内存方式）。（负回归测试，不是功能成功读数）
`sample_new.txt` 是一组 `FAILED seed/tests/test_c16_core.py::...` 的 pytest 汇总行；`cn_sample.txt` 是中文对话样例。

## ★ 原理（它为什么这么做 / 机制是什么）

- **feedback certificate 的语义边界**：`mut.py` 说明「past replay evidence does not justify future deployment of a changed learning capacity」→ 只有 replay 证据时，buffer_size 扩张必须被拒（REPLAY_EVIDENCE_ONLY）。这是「证书核验按语义变化分类」的负回归。
- 3 个 checkpoint 是 幻梦 的测试现场快照：目录名含日期 20261104（acceptance/cycle/diff 三种测试），文件大小 63–104 KB 说明不是正式主体存档。未读其结构（推测为 Seed 状态 JSON，不作断言）。

## ★ 怎么实现（方法、命令、参数、阈值）

- 测试入口：`mut.py`（需 `D:\幻梦` 的 `mind_seed` 包可导入）；本轮未跑。
- 判据（docstring 自述）：`REPLAY_EVIDENCE_ONLY` 拒绝 buffer_size 扩张，core 状态不变。
- 复算大小：`Get-ChildItem D:\tmp -Recurse -File -Force | Measure-Object Length -Sum` → 6 / 247,002。
- 未读：3 个 checkpoint JSON 的内容、`sample_new.txt` 全文。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- `D:/tmp/mut.py` 的 docstring（`FORGETTING_CONTRACT.md` 概念）。
- `D:/幻梦` 的 `mind_seed`（import 路径）与 `seed/tests/test_c16_core.py`（sample_new.txt 的 FAILED 名）。
- 无外部论文/URL。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**临时残留**（mtime 2026-11-04~11-05）。
- 读数：6 文件 / 247,002 B / 12 目录；3 checkpoint 63,878+63,878+103,800=231,556 B；mut.py 12,786；cn_sample 594；sample_new 2,066。
- 6 文件已全量入 `code/ext-droot-tmp`（247,002 B）。
- **无能力读数**（没有运行）。

## 到哪一步（事实层）

- 3 个 general-intelligence_* 目录各只有 1 个 checkpoint JSON + artifacts/journal 结构；cft_test 是空目录（与 `D:\cft_test` 不同——后者 20 文件）。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

内容已在 code；要重跑 mut.py 需 幻梦 环境（`mind_seed`）。临时目录无重建的必要。`deletion_readiness: partial` 只因未读 checkpoint 全文。

## 关键代码

```python
# D:/tmp/mut.py 的 docstring（前 18 行要点）
"""Test negative regression: feedback certificate rejects buffer_size expansion.
...
4. Rejection as REPLAY_EVIDENCE_ONLY (not INVALID_CERTIFICATE)
5. Core state unchanged after rejection
...
Evaluation isolation: measure_action_error() uses copy.deepcopy(runtime) ...
Red line acknowledgment: ... does NOT claim "通用智能 achieved" ...
"""
from mind_seed.core import CoreConfig, SeedCore
from mind_seed.organ import ToySignalOrgan
from mind_seed.runtime import SeedRuntime
```

## 坑与教训

1. **`D:\tmp` 不是空的临时目录**：里面有 幻梦 的旧 checkpoint 与负回归测试 `mut.py`，不能 `rmdir` 式把它当缓存。
2. **`D:\tmp\cft_test` 是空的**，别与 `D:\cft_test`（20 文件的验收目录）混。
3. **负回归测试的结论不能反着写**：mut.py 断言的是"证书正确拒绝"，不是"能力提升"。
4. `sample_new.txt` 的 FAILED 是 pytest 名称行，不代表当前状态。

## 待办 / 可清理项

- **可清理候选**（cleanup_candidate: true）：6 文件全在 code（247,002 B）→ 可删 D:\tmp；仅建议。
- 未做：读 3 个 checkpoint、跑 mut.py。
