---
id: ach-ws-droot-multimodal-sensor-training
title: D:/TRAINING_MULTIMODAL_LOG.jsonl：只训传感器参数的多模态训练（第 5 次 accepted=true，形状是硬骨头）
type: achievement
status: done
created: 2026-11-02
updated: 2026-11-02
summary: 54 行训练日志记录 7 次尝试：前 4 次 `accepted=false`，第 5 次（950 步）**accepted=true**，末次读数 color n=20 **1.0** / shape n=20 **0.75** / audio n=30 **1.0**，seen_color **1.0** / seen_shape **1.0**；每次 note 都写 "Only sensor parameters trained; original 160D F parameters kept fixed"。即：在冻结 160 维主干的前提下，只训约 25 万参数的新传感器适配器，就能把 color/audio 拉满、shape 只到 0.75。
tags: [多模态, 传感器适配, 训练日志, directml, brain3, 读数]
source_paths:
  - D:/TRAINING_MULTIMODAL_LOG.jsonl
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "TRAINING_MULTIMODAL_LOG.jsonl 全文 54 行读完（7 次 start→progress→complete 循环，逐行抽出最终读数）"
deletion_readiness: partial
what_would_be_lost: "若删掉该 jsonl（24,023 B）：①7 次尝试的**完整训练轨迹**（每 80 步的 train_loss 与三模态 eval）消失；②**第 5 次 accepted=true 的判据现场**（final_eval 与 seen/heldout 计数）消失；③「shape 一直上不去」这条负结果的唯一原始记录消失。按「② 原料能否拿回来」：**日志是运行产物**，重跑训练可生成同类日志，但**当时那次 accepted=true 的具体权重/配置不在本文件里**（只有统计），且入口脚本未记录 ⇒ 判 partial。"
material_only: true
reproduce: |
  1) 【日志原料可再生（有条件）】这是训练运行输出，重跑同一训练即产生同类 jsonl；但**本文件没有记录入口脚本名与完整命令**，只有每次 `start` 事件里的参数（见下）。要精确复现必须先在 brain3 项目里找到"只训 sensor 参数"的入口。
  2) 【每次 start 事件的固定参数（可直接照抄）】`backend: privateuseone:0`（DirectML）、`official_step: 28315`、`dim: 160`、`param_new: 225106~252226`（每次不同）、`data: "render_entities RGB pixel task + generated waveform actual tensor"`、`heldout_pairs: [0,5,10,15]`（4 个留出）、`train_pairs: [1,2,3,4,6,7,8,9,11,12,13,14]`（12 个训练）。
  3) 【判据（完整事件）】每个 `start` 后有若干 `training_progress`（步数 80/160/…），最后 `complete` 带 `accepted` 布尔与 `final_eval`（color/shape/audio 的 n、full_vocab_acc、ce）以及末次新增的 `seen_color/seen_shape`。
  4) 【判档】日志属原料，不进 `code/`；判 `partial` 是因为**权重与入口脚本没有登记**，删掉日志后无法复原那次 accepted=true 的现场。
references:
  - D:/TRAINING_MULTIMODAL_LOG.jsonl:1（第一次 start：official_step 28315 / dim 160 / param_new 252226 / steps 8 / heldout_pairs [0,5,10,15]）
  - D:/TRAINING_MULTIMODAL_LOG.jsonl:3（第一次 complete：accepted **false**，final color 0.0 / shape 0.0 / audio 0.0）
  - D:/TRAINING_MULTIMODAL_LOG.jsonl:10（第二次 complete：accepted **false**，final color 0.65 / shape 0.25 / audio 0.333）
  - D:/TRAINING_MULTIMODAL_LOG.jsonl:25（1000 步 complete：accepted **false**，color **1.0** / shape 0.05 / audio **1.0**）
  - D:/TRAINING_MULTIMODAL_LOG.jsonl:40（1000 步 complete：accepted **false**，color 1.0 / shape **0.0** / audio 1.0）
  - D:/TRAINING_MULTIMODAL_LOG.jsonl:41-54（第 5 次：950 步，含 `seen_color`/`seen_shape` 字段）
  - D:/TRAINING_MULTIMODAL_LOG.jsonl:54（第 5 次 complete：**accepted true**，color n=20 **1.0** / shape n=20 **0.75** / audio n=30 **1.0**，seen_color **1.0** / seen_shape **1.0**，elapsed 28.81 s）
relations:
  - type: evidence_for
    target: proj-ws-brain3-research
    evidence: "`official_step: 28315` 与 `dim: 160` 对应 brain3 的 checkpoint 与状态维度；每次 complete 的 note 都写 “original 160D F parameters kept fixed” ⇒ 这是 Brain3 上的传感器适配实验"
---

## 成果是什么

**一次严格受控的多模态传感器适配实验**：主干（F，160 维）**冻结不动**，只训练约 **22.5–25.2 万**新增参数（`param_new`），目标是让三模态（color / shape / audio）在留出对上可判——并在第 5 次尝试达到 `accepted=true`。

## ★ 原理（为什么这么做 / 机制是什么）

- **"只训传感器、冻结主干"是把两个问题分开**：主干是否已具备可用表征（冻结），以及新模态能否被**适配**进该表征（只训适配器）。`note` 每次都强调 "Only sensor parameters trained; original 160D F parameters kept fixed" —— 这是把"能力来自哪里"钉死的做法（对应 `dec-ws-keep-negative-evidence` 的不可静默原则）。
- **留出对固定为 `[0,5,10,15]`**（4 个），训练 12 个 —— 分母与划分在 7 次尝试中**完全一致**，所以跨 run 的读数可比。
- **为什么 shape 最难**：color/audio 都在后期饱和到 1.0，而 shape 在 0.0–0.75 之间波动（第 3 次甚至 0.05，第 4 次 0.0）⇒ **形状是高维/几何判别**，比颜色（低维）与音频（时序）更难线性读出。

## ★ 怎么实现（方法、命令、参数、阈值）

- 后端：`privateuseone:0`（DirectML，AMD 卡）。
- 固定量：`dim: 160`、`official_step: 28315`、`heldout_pairs: [0,5,10,15]`、`train_pairs` 12 个、`param_new` 每次 225,106–252,226。
- 步数梯度（前 4 次）：**8 → 400 → 1000 → 1000**；第 5 次 **950** 步（`elapsed_seconds` 28.81 s，≈33 步/秒 —— 只训 25 万参数才有这个速度）。
- 判据：`complete.accepted`；读数分三组 `{n, full_vocab_acc, ce}`，第 5 次另加 `seen_color/seen_shape`（在**已见**样本上的准确率，用于与留出对照）。
- **入口脚本未记录**：日志里没有命令与脚本名 ⇒ 「怎么触发」这一步**必须补**（见 待办）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 唯一的现场就是这 54 行 jsonl（行号见上）。
- **未记录**：入口脚本、任务生成器（`render_entities`）、音频合成方式、以及"什么阈值算 accepted"的判据定义 ⇒ **参考来源不完整**，只能反推。

## ★ 完成了什么（状态 + 可复算读数）

| 次数 | 步数 | accepted | final color | final shape | final audio |
|---|---|---|---|---|---|
| 1 | 8 | ❌ | 0.0 | 0.0 | 0.0 |
| 2 | 400 | ❌ | **0.65** | 0.25 | 0.333 |
| 3 | 1000 | ❌ | **1.0** | 0.05 | **1.0** |
| 4 | 1000 | ❌ | 1.0 | **0.0** | 1.0 |
| **5** | **950** | ✅ | **1.0** | **0.75** | **1.0** |

第 5 次另含：`seen_color 1.0 / seen_shape 1.0`（已见样本满分）⇒ 留出与已见的 gap 集中在 **shape**（1.0 → 0.75）。

- 复算：`Get-Content D:\TRAINING_MULTIMODAL_LOG.jsonl | Select-String '"event": "complete"'`。
- 规模读数：文件 **24,023 B / 54 行 / 7 次运行**。

## 坑与教训

- **前 4 次 `accepted=false` 但读数在涨**（color 0 → 1.0）：说明 `accepted` 不是"某个模态达标"而是**全部达标**的合取判据 —— 只看 color 会误判成功。
- **shape 卡在 0.0–0.75**：这是本实验最值得留下的负结果 —— 颜色/音频能饱和、几何形状不能。
- 第 4 次 shape 竟然回到 **0.0**（比第 3 次的 0.05 更差）⇒ 该模态**不稳定**，不是"步数不够"的单调解。

## 待办 / 可清理项

`cleanup_candidate: false`。要提升可删性：①补记录入口脚本与命令；②补"accepted 的判据定义"（阈值与分母）；③若当时存了权重，登记它的路径。