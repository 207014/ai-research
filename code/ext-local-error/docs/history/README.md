# Brain3 历史材料索引

这里的内容用于溯源、复核和恢复，不是当前设计、任务表或训练准入入口。当前工作只从项目根目录的 [README](../../README.md)、[唯一设计文档](../BRAIN3_ARCHITECTURE.md)、[施工表](../PROJECT_ROADMAP.md)、[统一训练计划](../UNIFIED_TRAINING_PLAN.md) 和 [本地准备回执](../LOCAL_TRAINING_READINESS.json) 进入。

本轮归档基于提交 `59f2093` 的工作树完成。归档清单、文件身份和保护资产记录在 [cleanup_manifest.json](2026-10-26/cleanup_manifest.json)。归档过程不启动训练，不改 checkpoint、训练语料、模型分词器或冻结验收资产。

## 2026-10-26

- [历史路线图记录](2026-10-26/PROJECT_ROADMAP_RECORDS.md)：从当前施工表移出的旧现场记录。里面的“当前”“进行中”“唯一 WIP”和命令只描述当时状态。
- [历史设计记录](2026-10-26/DESIGN_RECORDS.md)：从唯一设计文档移出的旧课程、实验和测量记录。它们不覆盖 A1–A18 与 §3.0.1–§3.0.4。
- [历史训练与问题记录](2026-10-26/HISTORY_20261026.md)：旧路径训练、失败和复核记录。文件开头已有非权威声明。
- [旧硬件探针](2026-10-26/admission_hardware_probe_20261026.json)：旧的三事件、零 optimizer update 记录，不能作为当前硬件准入收据。当前探针入口是 `tools/admission_hardware_probe.py`，准入由统一训练 readiness 再核对。
- [归档交付包](../../history/2026-10-26/delivery/2026-10-26/)：保留原始恢复包、日志和当时的源码包。它们的原始文件名和 recovery receipt 路径不改写；目录中的源码和操作说明是历史失败基线，不能覆盖当前工作树，也不能直接授予训练资格。
- [退役源码文本](../../history/2026-10-26/retired_source/)：旧聊天、旧 admission、云机诊断和孤立实验脚本均改为 `.py.txt` 保存，防止被误当成可执行入口。Git 仍保留它们的原始删除历史。
- [历史评估输出](../../history/2026-10-26/eval/)：只移动了 eval 根目录中 76 个无现役引用的文件；`eval/entity_holdout*`、`eval/chinese_clean`、`eval/foundation_competency`、`eval/chinese_development`、`eval/depth_control` 和 `eval/comprehension` 等现行或仍有用途的资产保留在原位置。

## 资产位置迁移

| 原位置 | 当前保存位置 | 说明 |
|---|---|---|
| `docs/HISTORY_20261026.md` | `docs/history/2026-10-26/HISTORY_20261026.md` | 历史叙述，保留原文并加非权威前缀 |
| `docs/admission_hardware_probe_20261026.json` | `docs/history/2026-10-26/admission_hardware_probe_20261026.json` | 原始旧回执，字节哈希保留 |
| `delivery/2026-10-26/` | `history/2026-10-26/delivery/2026-10-26/` | 22.85 GB 恢复包与 7 个配套文件，目录整体移动 |
| `tools/chat_current.py`、`tools/admission_check.py` | `history/2026-10-26/retired_source/tools/*.py.txt` | 退役入口，当前目录不再提供旧兼容实现 |
| `tools/failure_forensics.py` | `history/2026-10-26/retired_source/tools/failure_forensics.py.txt` | 绑定已到期云机路径的旧诊断入口 |
| `experiments/analysis/*.py`（6 个） | `history/2026-10-26/retired_source/experiments/analysis/*.py.txt` | 无现役调用的旧实验实现 |
| `eval/` 根目录 76 个未跟踪结果 | `history/2026-10-26/eval/` | 保留文件名与内容哈希 |
| `history/2026-10-26/legacy_corpus_out/tokens/bpe32k.json` | `eval/chinese_clean/block_tokenizer.json` | 冻结 Chinese-Clean 原块的活动读取位置，SHA256 `22707eecb39977d117452ab20710fe6d17cb4c2fdf13066d4b69f569ef25ee6c` |

`ARCHIVE_*_RECOVERY/INVENTORY.json` 等回执中的旧路径是当时真实记录，不因目录整理改写。需要恢复时先看它们的原始身份，再按当前入口和清单执行，不直接照抄旧文档命令。

## 2026-10-26 项目外旧目录归档

D 盘根目录下 7 个不在当前项目内的旧目录已整体移入：

`history/2026-10-26/external_legacy/`

| 旧目录 | 文件数 | 字节 |
|---|---:|---:|
| 新版小梦 | 217,481 | 7,262,608,453 |
| brain3_cloud_migration | 210 | 3,641,757,091 |
| brain3_upload_20261020 | 6 | 3,219,493,721 |
| brain3_deadline | 20 | 1,205,721,985 |
| brain3_checkpoints | 1 | 116,391,936 |
| brain3_dialogue_stage | 3 | 32,057,979 |
| 实验 | 2,189 | 88,422,127 |

每个目录的逐文件 SHA256 聚合树哈希、原始路径和移动时间记录在 [external_legacy_manifest.json](2026-10-26/external_legacy_manifest.json)。移动为同盘整体搬迁，不删除、不改写文件；这些目录属于历史材料，不是当前入口。
