---
id: proj-ext-flybrain-connectome
references:
  - https://storage.googleapis.com/flywire-data/codex/data/fafb/783/
  - https://doi.org/10.1038/s41586-024-07558-y
  - C:/AI/小梦2/docs/architecture/果蝇脑架构先验-20260923.md:7-10
  - C:/AI/小梦2/debug-run/s_00_ours.py
title: 飞脑研究——FAFB 783 果蝇全脑连接组快照（61.5 MB，7 个压缩表）
type: project
status: done
created: 2026-11-01
updated: 2026-11-01
summary: 果蝇全脑连接组快照 fafb-783：7 个 gz 表共 61.5 MB（connections 50.3 MB、coordinates 5.3、labels 4.8、neurons 1.7）。小梦2 的果蝇脑架构先验（蘑菇体拓扑读数）由它算出；来源为公开桶 flywire-data + Nature 2024 doi，可重下性未实测。
tags: [果蝇, 连接组, FAFB, flywire, 外部数据]
source_paths:
  - C:/AI/飞脑研究/fafb-783
  - C:/AI/小梦2/docs/architecture/果蝇脑架构先验-20260923.md
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 2
  notes: "本卡实测逐个文件体量（7 个 gz 全列出）；**未解压、未读表内容**；来源与 schema 来自 `果蝇脑架构先验-20260923.md:7-10` 的原文（该文已逐字抢救）"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 C:/AI/飞脑研究，会失去 **61.5 MB 的原始连接组快照**。**可重下性**：`果蝇脑架构先验-20260923.md:7-9` 记明来源为公开桶 `https://storage.googleapis.com/flywire-data/codex/data/fafb/783/`（快照 783，出处 Nature 2024 Dorkenwald et al., doi:10.1038/s41586-024-07558-y），并由小梦2 主线程**下载后校验**过 ⇒ **理论可重下**；但**本卡没有它的逐文件校验和**，也**未核实该桶现在是否仍提供 783 快照** ⇒ 不能承诺等价。**另**：所有**派生读数**（度分布、蘑菇体拓扑、扩张/收缩比等）都在 `code/ext-xiaomeng2/docs/果蝇脑架构先验-20260923.md` 与 `know-ext-drosophila-mushroom-body-prior` 里，**不依赖原始表**即可引用。"
relations:
  - type: reused_in
    target: proj-ext-xiaomeng2
    evidence: "C:/AI/小梦2/docs/architecture/果蝇脑架构先验-20260923.md:6-10 —— 该文的全部数字都出自 `C:/AI/飞脑研究/fafb-783/`（表 `connections.csv.gz`，列 pre_root_id/post_root_id/neuropil/syn_count/nt_type），并由该仓 `debug-run/s_*.py` 复算"
---

## 是什么

`C:\AI\飞脑研究\fafb-783` 是**果蝇全脑连接组**（FAFB = Full Adult Fly Brain；快照 783）的外部数据快照，只含 7 个压缩表（**本卡实测体量**）：

| 文件 | 体量 |
|---|---|
| `connections.csv.gz` | **50,289,304 B（50.3 MB）** |
| `coordinates.csv.gz` | 5,314,546 B |
| `labels.csv.gz` | 4,771,292 B |
| `neurons.csv.gz` | 1,679,884 B |
| `consolidated_cell_types.csv.gz` | 901,707 B |
| `classification.csv.gz` | 934,402 B |
| `connectivity_tags.csv.gz` | 637,719 B |
| **合计** | **61.5 MB / 7 文件** |

## 到哪一步（事实层 · 来源与 schema）

**来源与出处**（照抄 `C:/AI/小梦2/docs/architecture/果蝇脑架构先验-20260923.md:7-10` 原文）：

- 数据路径 `C:\AI\飞脑研究\fafb-783\`（**仓库外**，由小梦2 主线程下载并校验；快照 **783**）；
- 公开桶 `https://storage.googleapis.com/flywire-data/codex/data/fafb/783/`；
- 出处 **Nature 2024 Dorkenwald et al., doi:10.1038/s41586-024-07558-y**；
- 表结构：`connections.csv.gz` = `pre_root_id, post_root_id, neuropil, syn_count, nt_type`；
- 读取方式（该项目的做法）：**全程 `gzip` + 750,000 行/块流式**，未把 3.87M 行整表载入两次（`:10`）。

## 结论与留下的资产（语义层）

**这份数据的结论不在本卡，而在两处（都已入库）**：

1. `know-ext-drosophila-mushroom-body-prior` —— 从它算出的**可用先验与借用边界**（蘑菇体 ALPN 685→KC 5177 扩张 7.558×、KC→MBON 收缩 53.93×、DAN 的 54.96% 突触落在读出层、APL 2 个覆盖 99.79% KC；以及"只借形状不借数值""连接组给不了活动/功能量"等红线）。**该卡的读数不依赖原始表即可引用。**
2. `code/ext-xiaomeng2/docs/果蝇脑架构先验-20260923.md` —— 含全部度分布/SCC/多模态汇聚读数与**复算脚本清单**（`debug-run/s_00_ours.py` … `s_06_numbers.py`，数字在 `reports/S/`）。

## 坑与教训

1. **外部数据要记"快照号 + 桶 + 论文出处"三件套**：本卡能给出可重下路径，靠的就是那三样被写进了文档。**没有这三样的数据等于不可重下。**
2. **大表不要整表载入**：50 MB 的 gz 解压后是 3,869,878 行 / 34,153,566 突触；项目用 **750k 行/块 gzip 流式**处理 —— 这是低内存复算的现成口径。
3. **"结构数据"不等于"活动数据"**：连接组只有谁连谁；**稀疏编码/激活率/学习率这类功能量在表里根本不存在**（`果蝇脑架构先验-20260923.md:14, :340-344`）。

## 待办 / 可清理项

- **未做**：解压验行数（应与原始 3,869,878 行对账）、算逐文件 sha256、核实公开桶是否仍提供 783 快照。
- 在完成上面三项之前：**不要删**（若桶仍在且校验通过，可降级为可重下）。

> **删除就绪度口径**：`C:\AI\飞脑研究` 能否删除以本卡为准（本项目唯一 project 卡），当前 **`partial`** —— 派生读数已入库，原始快照未加校验和、可重下性未实测。

## ★ 原理（它为什么这么做 / 机制是什么）

**外部连接组只能借"形状与比值"，不借数量级，更不借功能量**：这份数据是结构（谁连谁、几个突触、神经毡位置），**不含活动**（激活率/学习率/稀疏编码都不存在）⇒ 只能用于拓扑对照，不能当"她应该怎么激活"的证据。

## ★ 参考了什么

- **公开上游**：`https://storage.googleapis.com/flywire-data/codex/data/fafb/783/`（快照 **783**）—— 逐字记录在 `C:/AI/小梦2/docs/architecture/果蝇脑架构先验-20260923.md:7-9`。
- **论文出处**：Nature 2024 **Dorkenwald et al., doi:10.1038/s41586-024-07558-y**（同一处）。
- **表结构**：`connections.csv.gz` = `pre_root_id, post_root_id, neuropil, syn_count, nt_type`（`:9-10`）。
- **本地复算脚本**：`C:/AI/小梦2/debug-run/s_*.py`（`s_00_ours` … `s_06_numbers`），数字在 `reports/S/`（`:384-395`）。