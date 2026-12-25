---
id: ach-ext-dn-growth-bounded-production-chain
title: DN-Growth P1-v2 成果——受限真实文件闭环（两独立进程 write/read 经验、memory 选真 action、ledger seq 6）
type: achievement
status: done
created: 2026-11-01
updated: 2026-11-01
summary: P1-v2 受限真实文件闭环：p1-ledger-v8 + 严格 RUNTIME_VERIFIED + 五项全绑定；memory 从候选中选出真实 read action，结算到 ledger sequence 6；重复 request 篡改 fail closed；507 passed。登记 CANDIDATE/BOUNDED_PRODUCTION_CHAIN。
tags: [成果, DN-Growth, P1-v2, 账本, 原子闭环, 受限生产链]
source_paths:
  - C:/AI/xiaomeng成品/数字神经生长体：DN-Growth/18_文档清单与哈希_v1.0.md
  - C:/AI/xiaomeng成品/数字神经生长体：DN-Growth/20_P1v2单一预测生命周期账本设计记录.md
confidence: medium
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "读 18 号清单「当前结论」段全文（:120-122，含读数与限定）；20 号设计记录(69,472 B)已逐字抢救但**未逐行读** ⇒ confidence 记 medium"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 C:/AI/xiaomeng成品，会永久失去该闭环的**原始证据与实现**：18:122 给出的原始证据 SHA256 `7B42FB27B3A0FA3E1BF957DD1FC5C35A03986CAB596A4C766507BDF7AE9DF345` 所指向的产物、`实现/` 下 578 个 py（p1_ledger_core / DurableWAL / dn_adaptive_core / dn_memory_consumer 等候选内核）与 `训练数据和日志/`。本卡承接了读数与限定，设计记录与清单已逐字抢救 ⇒ partial。"
salvaged_code:
  - code/ext-xiaomeng-product/dn-growth/18_文档清单与哈希_v1.0.md
  - code/ext-xiaomeng-product/dn-growth/20_P1v2单一预测生命周期账本设计记录.md
  - code/ext-xiaomeng-product/dn-growth/19_P1数字神经核心施工记录.md
relations:
  - type: evidence_for
    target: proj-ext-xiaomeng-product
    evidence: "C:/AI/xiaomeng成品/数字神经生长体：DN-Growth/18_文档清单与哈希_v1.0.md:122 —— 该段是该权威仓登记的「实现层」最新读数（p1-ledger-v8 受限生产链）"
---

## 成果是什么

DN-Growth 的 **P1-v2 账本线**拿到一个**受限但完整**的真实文件闭环：**两个独立进程**完成"写/读经验 → 重启恢复 → 由 memory 从候选里选出真实 read 动作 → 再授权/执行/独立验证/结算"，并在**动作之前**对两类攻击 fail closed。

**登记口径（`18_文档清单与哈希_v1.0.md:122` 逐字要点）**：

> 2026-09-07 当前实现升级为 `p1-ledger-v8`：新增**严格 `RUNTIME_VERIFIED`**、prediction/action/BodyOutcome/verifier/evidence **全绑定**、runtime **ledger-bound memory admission**、统一 ledger/memory/manifest 恢复、**跨进程 request 去重**和 `main.py --mode production-task` 受限真实文件闭环。

## 可复算的读数

| 项 | 读数 |
|---|---|
| 账本版本 | **`p1-ledger-v8`** |
| 严格判定 | **严格 `RUNTIME_VERIFIED`** |
| 绑定范围 | prediction / action / **BodyOutcome** / verifier / evidence **全绑定** |
| 记忆准入 | **runtime ledger-bound memory admission** |
| 恢复 | 统一 **ledger/memory/manifest** 恢复 |
| 去重 | **跨进程 request 去重** |
| 闭环形态 | `main.py --mode production-task` 的**受限真实文件**闭环 |
| 实测过程 | **两个独立进程**完成 **write/read 经验**；**恢复后由 memory 从 read/write 候选中选择真实的 read action**；再次授权/执行/**独立验证**/结算至 **ledger sequence 6** |
| 负控（fail closed） | **重复 request 与 memory 篡改都在 action 之前 fail closed** |
| 回归 | 本阶段相关最终回归 **507 passed** |
| 原始证据 | SHA256 **`7B42FB27B3A0FA3E1BF957DD1FC5C35A03986CAB596A4C766507BDF7AE9DF345`** |
| 登记等级 | **`CANDIDATE/BOUNDED_PRODUCTION_CHAIN`** |

**为什么"两独立进程 + memory 选真 action"是关键**（本卡判断，依据同段文字）：它同时验证了三件平时最容易自欺的事 —— ① 经验确实**跨进程**落到了账本（不是同进程内存假象）；② 重启后**记忆真的改变了下一次选择**（从候选中选出 read，而不是走默认路径）；③ 结算有**唯一的序号**（`ledger sequence 6`）可对账。再加上两类 fail-closed 负控发生在**动作之前**，这套闭环的"假通过"空间被压得很小。

## 交付物位置

- 设计记录：`C:/AI/xiaomeng成品/数字神经生长体：DN-Growth/20_P1v2单一预测生命周期账本设计记录.md`（69,472 B，**已逐字抢救**）。
- 施工记录：同目录 `19_P1数字神经核心施工记录.md`（41,385 B，已逐字抢救）。
- 版本锚：同目录 `18_文档清单与哈希_v1.0.md`（`当前结论` 段）。
- 实现（**未抢救**）：`C:/AI/xiaomeng成品/实现/`（`p1_ledger_core.py`、`p1_ledger_wal.py`、`dn_adaptive_core.py`、`dn_memory_consumer.py` 等）。
- 相关口径：`know-ext-subject-runtime-operating-laws`（"现象不是能力"与称能力完成所需证据）、`proj-ext-general-intelligence`（P0-P9 与 G0-G8 门禁）。

## 复现方式

```powershell
# 1) 先核对版本锚（清单 vs 磁盘，逐项 sha256；注意清单自排除 18 自身）
#    C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\18_文档清单与哈希_v1.0.md 的「当前文件清单（2026-09-03 扫描）」段
# 2) 复现闭环需要受限真实文件环境与两个独立进程：
#    main.py --mode production-task
#    判据：memory 从 read/write 候选中选出真实 read action；结算到 ledger sequence N；重复 request/篡改在 action 前 fail closed
# 3) 回归：本阶段相关最终回归 507 passed
# 4) 原始证据锚：sha256 7B42FB27B3A0FA3E1BF957DD1FC5C35A03986CAB596A4C766507BDF7AE9DF345
```

## 未被验证的部分

- **登记等级本身是"受限"**：`CANDIDATE/BOUNDED_PRODUCTION_CHAIN` ⇒ **只证明受限真实文件环境闭环**（`18:122`）。
- **该段明确列出"不证明"的清单**（逐字要点）：不证明旧普通 `main` 综合循环已统一、runtime 治理记忆完成、完整 crash/介质矩阵、外部密码学认证、长期主体连续性、开放适应、数字生命、意识或 通用智能。
- **本卡没有复跑**：读数取自 18 号清单的登记段（不是我现场跑出来的），且 `实现/` 未读、原始证据产物未核。
- **与本项目其它成果的边界**：`task_learning_verified` 一类的"任务学习已成立"**不在本卡的证明范围**；这里证明的是**账本/记忆/恢复链路在受限环境里闭合**。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述**这张卡**；`C:\AI\xiaomeng成品` 能否删除以 `proj-ext-xiaomeng-product` 卡为准（当前 `partial`）。