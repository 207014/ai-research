---
id: proj-ws-brain3-research
title: 工作区侧的 Brain3（小梦）研究堆：深读报告、评审简报、架构契约与实验记录
type: project
status: paused
created: 2026-11-01
updated: 2026-11-01
summary: 工作区里围绕 Brain3 的文档与实验堆（项目本体在 D:\贝叶斯大脑）：rain3-deepdive/ 8 份深读报告、rain3-research/（1,576 文件 / 93 GB）、3 份根目录 brain3_*.md 报告与 docs/ 架构契约。已读评审简报与深读总报告，把验收硬门与接口口径内联。
tags: [brain3, 小梦, 研究, 文档, 验收]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-deepdive
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-research
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3_review_brief.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3_unified_execution_spec.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/docs/BRAIN3_ARCHITECTURE.md
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 3
  notes: "brain3_review_brief.md 读前 70/283 行（含验收硬门表与结构参数）；brain3-deepdive/00-项目深读总报告.md 读前 80/733 行；docs/BRAIN3_ARCHITECTURE.md 与 unified spec 已逐字保留但未读正文；brain3-research 93 GB 只做了文件类型计数"
deletion_readiness: partial
what_would_be_lost: "①`brain3-research/`（1,576 文件 / **93 GB**）的实验记录、301 个 log、checkpoint 镜像与脚本——**本库完全没有保留**；②`brain3-deepdive/` 7 份未读报告（01-core-model 54.7 KB、02-training-pipeline 60.4 KB、04-evaluation-instruments 63.6 KB、05-data-tools-ops 64.1 KB、06-tests-git-ops 58.2 KB、03-memory-and-structure 52.3 KB、07-学习速度设计诊断 12.9 KB）；③`docs/BRAIN3_ARCHITECTURE.md`(26.4 KB) 与 `brain3_unified_execution_spec.md`(13.3 KB) 已逐字保留。"
references:
  - "00-项目深读总报告.md:3-5（证据来源与「外部读者视角，不是权威」的边界）"
  - "00-项目深读总报告.md:28-36（五条硬约束表及其文档出处：docs/PROJECT_ROADMAP.md:9-30 等）"
  - "brain3_review_brief.md:26-39（实体验收硬门与「评测现场由实体自己写记忆、不预填」）"
  - "brain3_review_brief.md:60-64（结构参数：1.548B/4096/128k/ticks4/n_anchors32/RF 4097）"
salvaged_code:
  - code/ws-brain3-contract/BRAIN3_ARCHITECTURE.md
  - code/ws-brain3-contract/brain3_unified_execution_spec.md
relations:
  - type: depends_on
    target: proj-ws-neuron-lab
    evidence: "neuron_lab/REPORT.md:5-6 明确该学习核是「outside the Brain3 runtime and without touching checkpoints/brain3.pt」，即 Brain3 的旁路实验"
  - type: caused_by
    target: exp-ws-brain3-local-credit-cannot-build-conjunction
    evidence: "brain3_review_brief.md:13 与 :43-54 的硬门读数（连续问答 2/6、改口 0/3）是该经验的直接来源"
  - type: led_to
    target: dec-ws-brain3-single-checkpoint
    evidence: "00-项目深读总报告.md:32-36 列出五条硬约束（一个认知体/一个 checkpoint/一个入口/版本只由 Git 管/WIP=1）"
---

## 是什么

Brain3（小梦）是一个「单认知体、单 checkpoint、单训练入口」的 15 亿参数认知模型研究项目，**项目本体在 `D:\贝叶斯大脑`**（不在本工作区），云端训练副本在 `/root/autodl-tmp/brain3`。工作区里的是**它的研究/评审/实验外围**。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么只有一个 F、一个 checkpoint、一个入口**：要让「同一个意识体在成长」有物理对应物，必须排除并行结构（MoE/第二答案网络/并列 runtime），否则能力归因失效（`00-项目深读总报告.md:32`）。
**为什么事实外置**：慢权重只装规律与语言能力，可更新事实留给外部记忆（SQLite），因此**不能用「见过多少 token」衡量知识容量**。
**为什么验收不用普通 benchmark**：判据是「实体级连续性 + 长程记忆取数」，且**评测只在现场由实体自己写记忆**（`brain3_review_brief.md:39`）。

## ★ 怎么实现（方法、命令、参数、阈值）

入口：运行 `brain3.load_current()`、训练 `train_current.ps1` 的九个动作（唯一主线）。
判据（brain3_review_brief.md:26-52 的门表）：连续问答 **≥5/6**（当前 2/6、历史最好 4/6）、改口用新值 **≥2/3**（当前 0/3）、连续强于「解绑记忆库」、连续不弱于「状态清零」、状态范数 **<1000**、相邻重复率 **≤0.2**。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 00-项目深读总报告.md:3-5（证据来源与「外部读者视角，不是权威」的边界）
- 00-项目深读总报告.md:28-36（五条硬约束表及其文档出处：docs/PROJECT_ROADMAP.md:9-30 等）
- brain3_review_brief.md:26-39（实体验收硬门与「评测现场由实体自己写记忆、不预填」）
- brain3_review_brief.md:60-64（结构参数：1.548B/4096/128k/ticks4/n_anchors32/RF 4097）

## ★ 完成了什么（状态 + 可复算读数）

paused。本工作区侧 8 份深读报告 + 93 GB `brain3-research/`（未读日志与 .py 实现）；已读 `brain3_review_brief.md` 前 70/283 行与 `00-项目深读总报告.md` 前 80/733 行。
读数：当前 checkpoint step **2,060,988** / seen **7.97B**；语言 PPL **126.38**（1/2/4/8/16 拍 116.59/115.97/119.54/134.54/192.05）；硬门连续问答 **2/6**。

## 到哪一步（事实层）

| 目录/文件 | 实测 | 内容 |
|---|---|---|
| `brain3-deepdive/` | 8 文件 / 0.43 MB | 00-项目深读总报告(80.6 KB)、01-core-model(54.7)、02-training-pipeline(60.4)、03-memory-and-structure(52.3)、04-evaluation-instruments(63.6)、05-data-tools-ops(64.1)、06-tests-git-ops(58.2)、07-学习速度设计诊断(12.9) |
| `brain3-research/` | 1,576 文件 / **93,415.96 MB** | `.py`×637、`.log`×301、`.json`×193、`.sh`×119；含 MODEL_DESIGN_REVIEW.md(97 KB)、RUNS_20261022_repair_and_long_course.md(89.8 KB)、LONG_TERM_TASK_V3.md(44.8 KB) 等 |
| 根目录报告 | 3 文件 | `brain3_learning_circuit_report.md`(32.1 KB)、`brain3_review_brief.md`(17.6 KB)、`brain3_unified_execution_spec.md`(13.3 KB) + `brain3_architecture_current.png`(628 KB) |
| `docs/` | 3 文件 / 0.05 MB | `BRAIN3_ARCHITECTURE.md`(26.4 KB)、`PROJECT_ROADMAP.md`(425 B)、`architecture/m1-cross-modal-audit-20261004.md`(28.7 KB) |

## 结论与留下的资产（语义层）

**读到的验收硬门与接口口径**（`brain3_review_brief.md:26-52` 原文数字）：

| 门 | 要求 | 当前 checkpoint | 历史最好 |
|---|---|---|---|
| 连续模式 6 题答对 | ≥5/6 | **2/6** | 4/6 |
| 改口用新值 | ≥2/3 | **0/3** | 2/3 |
| 连续模式强于「解绑记忆库」 | 需成立 | 无记忆对照 **0/6** | 0/6 |
| 连续模式不弱于「状态清零」 | 需成立 | 状态清零 **0–1/6** | 0/6 |
| 状态范数 < 1000 | — | 40–50（有界） | 39.9–50.0 |
| 相邻回复重复率 ≤ 0.2 | — | 0.15（通过） | 0.79（未通过） |
| 语言 CE | — | 约 5.8–6.0（基线 6.07） | 同 |

模型结构关键参数（`brain3_review_brief.md:60-64`）：参数量约 **1.548B**；`dim=4096`、`vocab=128000`、`ticks=4`（运行时多用 2）、`n_anchors=32`；编码器 6 层 causal Conv1d，dilation `(1,2,4,8,16,32)`；5 层 context residual conv，kernel `(65,128,256,512,1024)`，**感受野 4097 token**；`growth_base_dim=1024`、`cognitive_expansion_hidden=16384`、`blocks=2`。

五条硬约束（`00-项目深读总报告.md:32-36`）：一个认知体（不允许 MoE/专家路由/第二答案网络）、一个 checkpoint（`checkpoints/brain3.pt` 原地推进）、一个入口、**版本只由 Git 管**（禁止 `_old/_new/v2/latest` 后缀）、WIP=1（施工表 20 条永久规则）。

**留下的资产**：`docs/BRAIN3_ARCHITECTURE.md` 与 `brain3_unified_execution_spec.md` 逐字保留（`code/ws-brain3-contract/`，38.8 KB）。

## 坑与教训

- **工作区会给人「这就是项目」的错觉**：真正唯一的设计来源是项目内的 `docs/BRAIN3_ARCHITECTURE.md`、唯一进度来源是 `docs/PROJECT_ROADMAP.md`；本工作区的深读报告自述是「外部读者视角的整合与独立判断」，不是权威（`00-项目深读总报告.md:5`）。
- 工作区 `docs/PROJECT_ROADMAP.md` 只有 **7 行**（2026-10-20 对话训练器一张清单），与 26 KB 的架构文档体量极不匹配——它是一次局部复制，不是完整路线图。
- 93 GB 的 `brain3-research/` 是磁盘大头（本任务里单目录最大），其中 301 个 log 与 637 个 py 是最可能含方法与现场的部分。

## 待办 / 可清理项

`deletion_readiness: partial`。若用户要删，优先级：①`brain3-deepdive/` 7 份未读报告（合计 0.37 MB，成本极低，含评测仪器与训练管线口径）；②`brain3-research/` 的 `*.md` 与 `*.py`（637 个 py 里有实验实现）；`cleanup_candidate: false`。