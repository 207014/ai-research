---
id: dec-ws-deletion-ledger-csv
title: 决策：批量删除前先导出 CSV 台账（id / 场景 / 资源包），删除动作与台账分离
type: decision
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 清理成批内容时，本项目把「删了什么」先写成 CSV 台账再执行删除：`deleted_removed_maps.csv`(9.1 KB, 表头 id,scene,spawn,world_version) 与 `deleted_removed_assets.csv`(659 B, 表头 id,asset_type,manifest) 留在工作区的 cleanup-review 目录，而删除脚本本身只负责过滤与 unlink。代价是删除不可逆（台账只保信息不保内容）。
tags: [删除, 台账, 处置, 工程纪律, 决策]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/cleanup-review/deleted_removed_maps.csv
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/cleanup-review/deleted_removed_assets.csv
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/_remove_batch_maps.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "读了两个 CSV 各前 3 行（表头 + 首行数据）与 _remove_batch_maps.py 全文 69 行；两份 CSV 的完整行数未逐行核对"
deletion_readiness: partial
what_would_be_lost: "两张台账 CSV 是「已删掉哪些 id/场景/资源包」的唯一清单；删除脚本已逐字保留，但 CSV 未逐字保留到 code/。"
---

## 背景

strict3d（方块风）路线被推翻后，需要把 137 个地图 id 与 9 个资源 id 从三张权威 CSV 里移除、并删除对应场景与资源包。直接删会留下「不知道删过什么」的黑洞。

## 可选方案

1. **只删文件、不动台账**：最省事，事后无法回答「丢了哪些 id」。
2. **把删除动作写在脚本里，同时另存一份被删行**：即现在的做法。
3. **不删，只把 status 改成 archived**：可回滚，但注册表会继续被 Godot 扫描，仍需逐条屏蔽。

## 选了什么，为什么

选了 **方案 2**：`_remove_batch_maps.py:28-36` 在过滤时把命中的行收进 `removed` 列表，并在同一轮把被删清单导出成 `deleted_removed_maps.csv` / `deleted_removed_assets.csv`（落在工作区 `cleanup-review/`，与目标工程分离）。

**理由**：删除是物理的（`unlink` + `rmtree`），不可回滚；台账是唯一能回答「删了什么」的载体，且放在工作区（不受目标工程清理影响）。

## 代价与放弃的东西

- **放弃了可回滚性**：文件是真删（`_remove_batch_maps.py:56,62`），台账只有元信息（id、场景路径、manifest 路径），**不含内容**，无法据此恢复。
- 相比 旧场景备份方案那种「先 `shutil.move` 到工作区备份」的做法（`_remove_legacy_maps.py:6-11`），本次没有留副本。
- 台账与目标工程的 `registry.csv` 双份记录 id，需要人工保证两者一致（没有校验脚本）。

## 什么情况会让这个决策作废

- 如果注册表改为「只标记不删」，台账就不再必要（改为 status 字段即可，见 `_remove_legacy_maps.py` 之外的另一条路线）。
- 如果内容本身可重建（例如场景能由同一脚本从同一上游一键重生成），台账的重要性下降——但本次连生成脚本这条路也一起废弃了。