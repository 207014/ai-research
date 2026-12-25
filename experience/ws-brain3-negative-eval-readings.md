---
id: exp-ws-brain3-negative-eval-readings
title: 经验：三条 Brain3 负结果读数的引用纪律（引用前必须同时报对照口径）
type: experience
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 三条「看起来是正结果」的读数经复核全是负结果：binding_accuracy=1.0 实为锚点 off-by-one 复制任务（修正后 trained 0.3038 vs chance 0.3049）；深度先验 32.81% vs 多数类 35.16% 且无 holdout；foundation 尺 47.6% 低于强盲地板 51.4%、换序 292/292 答案串相同。引用这类读数必须先报对照口径。
tags: [负结果, brain3, 评测, 引用纪律, 留出]
source_paths:
  - C:/Users/<user>/.dsh/memory/topics/brain3-binding-accuracy-off-by-one-copy.md
  - C:/Users/<user>/.dsh/memory/topics/brain3-depth-prior-negative-result.md
  - C:/Users/<user>/.dsh/memory/topics/brain3-foundation-eval-ruler-caveats.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "三份主题文件全文（11/11/11 行）读完；它们是本机长期记忆里对 Brain3 读数的独立复核结论"
deletion_readiness: partial
what_would_be_lost: "三份主题文件在 C:\\Users\\<user>\\.dsh\\memory\\topics\\（**不在本工作区**，本库未保留其副本）；若它们被改或被清，本卡是唯一留存了这三条读数与纪律的地方。原始评测 JSON 与 `tools/binding_holdout.py` 的实现仍只在该项目里。"
relations:
  - type: evidence_for
    target: proj-ws-brain3-research
    evidence: "三条读数与 brain3_review_brief.md:43-54 的硬门读数（连续问答 2/6、改口 0/3）同向，是同一批复核对「看起来像正结果」的拆解"
  - type: led_to
    target: dec-ws-keep-negative-evidence
    evidence: "三份复核各自给出「不能引用为…」的结论与「要么重做独立留出，要么放弃」的处理路径，与「负结果永久保留 / 不可静默」四性质一致"
---

## 发生了什么

三个曾经被当作正结果引用的数字，被独立复核拆解成负结果：

| 读数（表面） | 复核后的事实 | 状态 |
|---|---|---|
| `binding_accuracy = 1.0` | 是 **anchor off-by-one 的复制任务**，不是绑定能力。正确 anchor 上 **trained 0.3038 vs chance 0.3049**、**held-out 0.1282 vs 0.2628**；词频捷径全 **0.000**、位置均衡，但**判死活短测未跑** | 不能引用为绑定成功；须先修 anchor 并跑独立留出 |
| `depth_classifier` 深度先验 | 本地 256 锚点 **32.81% vs 多数类 35.16%**；配对锚点上 prior 与 quota 逐个重合，**prior−quota = 0.00**；**无 holdout**（拟合与评分用同一批滚动数据） | 负结果，不能作为深度控制有效性的证据 |
| foundation 能力尺 **47.6%** | 292 题 / 584 计分项，**47.6% vs 随机 45.9%**，但**低于按题数加权强盲地板 51.4%**；**换序 292/292 答案串相同**（答案由候选措辞决定、与题面无关）；最小对照对按存档 584 行重算翻转 **5/142（3.5%）**，不是文档写的 4.2% | 引用时必须同时报强盲地板与换序结果 |

第三条还带两个**具体的陷阱题**：`quantity_compute_sum` **0.0%** vs `diff` **50%**；`causal_chain_root` **75%** 是因为**金标恒在下标 0**（位置泄漏）。

## 根因（不是表象）

三例的共同根因是**缺一个能把「模型的贡献」和「题面/位置/词频的贡献」分开的对照**：

- 第 1 例缺**正确锚点**（原实现的锚点偏一格，模型只需复读刚读到的 token）；
- 第 2 例缺**独立留出**（拟合与评分同批数据，prior 与 quota 逐个重合说明它根本没提供额外信息）；
- 第 3 例缺**强盲地板与换序对照**（换序 292/292 相同 = 答案与题面无关）。

## 代价

- 三处数字都曾进入过文档/叙事；复核后必须被撤回（本机纪律要求撤回结论进 `RETRACTED-CONCLUSIONS`）。
- 若按错误的 47.6% 或 1.0 推进训练决策，会得出「能力已经出现」的错误结论。

## 下次怎么做

1. **任何能力读数先问四件事**：对照臂是什么？地板是多少？有没有独立留出？换序/换措辞后答案变不变？
2. **位置与措辞泄漏要单独测**：`causal_chain_root` 的 75% 完全由「金标在下标 0」解释——这类题要打乱金标位置再测。
3. **文档与存档不一致时以存档重算为准**：最小对照对的翻转率文档写 4.2%，按存档 584 行重算是 **5/142 = 3.5%**。
4. **负结果保留**：这三条复核结论都应留在库里（本卡就是留存形式之一）。

## 当时的现场证据

- `brain3-binding-accuracy-off-by-one-copy.md`：`trained 0.3038 vs chance 0.3049`、`held-out 0.1282 vs 0.2628`、`词频捷径全 0.000`、`判死活短测未跑`。
- `brain3-depth-prior-negative-result.md`：`32.81% vs 多数类 35.16%`、`prior−quota=0.00`、`无 holdout`。
- `brain3-foundation-eval-ruler-caveats.md`：`47.6% vs 45.9%`、`强盲地板 51.4%`、`换序 292/292`、`翻转 5/142 (3.5%)`、`quantity_compute_sum 0.0% vs diff 50%`、`causal_chain_root 75% 是金标恒在下标 0`。