---
id: proj-ext-c-ai
title: C:\c\AI——OpenClaw 克隆、小梦2 reports 快照、xiaomeng 成品 checkpoint
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "C:/c/AI 2.7GB 三块：longxia=OpenClaw（github openclaw/openclaw）干净克隆 2.6GB（可重下）；小梦2/reports 199 文件 7.23MB 源码快照（已入 code）；xiaomeng成品/checkpoints/lm_ckpt_best.pt 19.9MB（已入 assets）。核心已入库。"
tags: [OpenClaw, longxia, 小梦2, xiaomeng, checkpoint, C盘c]
source_paths:
  - C:/c/AI
  - C:/c/AI/longxia
  - C:/c/AI/小梦2
  - C:/c/AI/xiaomeng成品
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 5
  notes: "列目录与实测大小；读 longxia README 前 20 行、git remote/log/status；列小梦2/reports 结构（199 文件 7.23MB）；列 xiaomeng成品（1 文件 lm_ckpt_best.pt 19.9MB）。未读 reports 源码正文。"
deletion_readiness: partial
what_would_be_lost: "无关键技术损失：小梦2/reports 199 文件 7.23MB → code/proj-ext-c-ai/xiaomeng2-reports/；lm_ckpt_best.pt 19.9MB → assets/xiaomeng-lm_ckpt_best.pt；longxia 是上游 https://github.com/openclaw/openclaw 的干净克隆（HEAD e604cf5b777，git status 0 改动），git clone 可重下。"
relations:
  - type: derived_from
    target: proj-ext-xiaomeng2
    evidence: "C:/c/AI/小梦2/reports 是 xiaomeng2 的 reports 快照（199 文件 7.23MB，src-prefix-be/src/xiaomeng/...）；与 proj-ext-xiaomeng2（C:/AI/小梦2 原根，已删）同源"
  - type: derived_from
    target: proj-ext-xiaomeng-product
    evidence: "C:/c/AI/xiaomeng成品/checkpoints/lm_ckpt_best.pt 与 proj-ext-xiaomeng-product 的 xiaomeng成品 同源（19.9MB checkpoint）"
---

## 是什么

`C:\c\AI`（实测 **2,728.7 MB / 32,471 文件**）是 C 盘根下 `c` 目录里的 AI 遗留副本，三块：

| 路径 | 大小 | 内容 |
|---|---|---|
| `C:\c\AI\longxia` | 2,645.2 MB | **OpenClaw**（个人 AI 助手）克隆：`openclaw.mjs`、`packages/`、`extensions/`、`apps/`、`ui/`、`docs/`、`skills/`…；git remote `https://github.com/openclaw/openclaw.git`，HEAD `e604cf5b777` "fix(release): trust update restart harness (#116301)"，`git status --short` 0 行（干净） |
| `C:\c\AI\小梦2` | 7.2 MB | 只有 `reports/`：`reports/BE/src-prefix-be/src/xiaomeng/...` 源码快照（199 文件；含 `continuous/{action_lifecycle,continuous_contracts,continuous_controller,continuous_observer,motion_tracker}.py`、`core/...` 等） |
| `C:\c\AI\xiaomeng成品` | 19.0 MB | 只有 `checkpoints/lm_ckpt_best.pt`（19,942,504 B） |

## ★ 原理 / ★ 怎么实现 / ★ 参考了什么

- **longxia**：OpenClaw 是开源项目（README 自述："OpenClaw is a personal AI assistant that learns and grows with you, running on your own devices — developed in the open by the OpenClaw Foundation"；MIT；GitHub `openclaw/openclaw`）。无自产改动（git 干净），按上游 README 构建/运行即可。
- **小梦2/reports**：旧 xiaomeng2 的源码报告快照；与知识库 `proj-ext-xiaomeng2` 同源（该卡保留）。未读源码正文。
- **xiaomeng成品 checkpoint**：旧 xiaomeng 成品 checkpoint；与 `proj-ext-xiaomeng-product` 同源。
- 参考：`https://github.com/openclaw/openclaw`；`proj-ext-xiaomeng2`、`proj-ext-xiaomeng-product` 卡。

## ★ 完成了什么（读数）

- 目录实测：`C:\c\AI` 2,728.7 MB / 32,471 文件；longxia 2,645.2 MB；小梦2 7.2 MB；xiaomeng成品 19.0 MB。
- 本次入库：`code/proj-ext-c-ai/xiaomeng2-reports/`（199 文件 7.23 MB）；`assets/xiaomeng-lm_ckpt_best.pt`（19.0 MB）；longxia 未入（上游克隆）。
- 原 `C:\c\AI` 仍在盘上（未删）。

## 坑与教训 / 风险

- longxia 是上游克隆，无自产技术；但若以后要离线用，需重新 clone。
- 小梦2/reports 与 xiaomeng 成品 checkpoint 与已删除的 C:\AI 原项目同源（本卡与既有 xiaomeng 卡互相指向）。

## 待办 / 可清理项

- 可删：longxia（重 clone）、reports/checkpoint 已有库内副本。
