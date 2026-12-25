---
id: exp-ext-brain3-eval-instruments
title: Brain3 的三类评估高估——复制任务报 1.0、负结果当有效性、低于强盲基线当达标
type: experience
status: falsified
created: 2026-11-01
updated: 2026-11-01
summary: Brain3 被实测揭出三类评估高估：①binding_accuracy=1.0 实为 anchor off-by-one 的复制任务（正确 anchor 上 0.3038 vs 随机 0.3049）；②depth 先验负结果（32.81% vs 多数类 35.16%、无 holdout）；③foundation 尺子 47.6% 低于 51.4% 强盲基线。
tags: [负结果, 评估器, 高估, holdout, 强盲基线, Brain3]
source_paths:
  - C:/Users/<user>/.dsh/memory/topics/brain3-binding-accuracy-off-by-one-copy.md
  - C:/Users/<user>/.dsh/memory/topics/brain3-depth-prior-negative-result.md
  - C:/Users/<user>/.dsh/memory/topics/brain3-foundation-eval-ruler-caveats.md
  - D:/贝叶斯大脑/tools/binding_holdout.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "读三条已核实记忆 topic 全文（各 11 行，含全部数字与判决）；`tools/binding_holdout.py`(17,759 B) 已逐字抢救，但其实现未逐行读。**未复核**产生这些数字的原始 run（memory 记为已核实结论）"
deletion_readiness: partial
what_would_be_lost: "若删掉 D:/贝叶斯大脑，会永久失去：`tools/binding_holdout.py`（本卡已逐字抢救）之外的评估器实现与原始 run 台账（`eval/`、`data/`、`reports`）。三类高估的数字与判据已在本卡 ⇒ partial。"
salvaged_code:
  - code/ext-bayesian-brain/binding_holdout.py
  - code/ext-bayesian-brain/BRAIN3_ARCHITECTURE.md
relations:
  - type: derived_from
    target: proj-ext-bayesian-brain
    evidence: "三条论点都出自 D:/贝叶斯大脑（Brain3）的评估器与工具：tools/binding_holdout.py（binding_accuracy）与 docs/（depth_classifier / foundation 尺子）；对应记忆 topic 的 source 字段为 session"
---

## 发生了什么

Brain3 的**评估器**给出过三类"看起来是能力"的读数，逐条被实测推翻：

**① `binding_accuracy = 1.0` 是 anchor off-by-one 的复制任务，不是绑定能力**（`topics/brain3-binding-accuracy-off-by-one-copy.md:11`）：

> 正确 anchor 上 **trained 0.3038 vs chance 0.3049**、**held-out 0.1282 vs 0.2628**；词频捷径全 0.000、位置均衡，但判死活短测未跑。该数字**不能引用为绑定成功**；须先修 anchor 并跑独立留出。

⇒ 即：在错误 anchor 下这个任务退化成"抄一下"，于是报出 1.0；把 anchor 修正成正确任务后，**训练侧与机会水平不可区分、留出侧显著低于机会**。

**② `depth_classifier` 先验是负结果**（`topics/brain3-depth-prior-negative-result.md:11`）：

> 本地 256 锚点 **32.81% vs 多数类 35.16%**；配对锚点上 prior 与 quota 逐个重合，**prior−quota = 0.00**。**无 holdout**，拟合与评分使用同一批滚动数据。结论：深度先验是负结果，**不能作为 Brain3 深度控制有效性的证据**。

**③ foundation 能力尺子低于强盲基线**（`topics/brain3-foundation-eval-ruler-caveats.md`）：**47.6% vs 随机 45.9%**，但**低于 51.4% 的 strong blind floor** ⇒ 不构成能力证据（只比随机高一点，且在强盲策略能达到的水平之下）。

## 根因（不是表象）

**三类问题的共同根因是度量口径，不是模型：**

1. **任务被误定义**（①）：anchor 错一位，任务从"绑定"退化成"复制"，于是任何实现都能拿 1.0 —— **指标越高越要先问"它在测什么"**。
2. **没有留出**（②）：同一批滚动数据既拟合又评分 ⇒ 数字反映的是"看过的东西"，不是能迁移的能力；且 `prior−quota=0.00` 说明该先验**没有提供任何超出配额的信息**。
3. **没有强盲基线**（③）：只与随机比会显得有提升；与**强盲策略下界**比才知道那是噪声。

## 代价

- 三个"能力读数"在相当长时间里是可以被引用的 ⇒ **任何基于它们的上层结论都必须重新检查**（这正是"读数错则全链错"的代价）。
- 更贵的是**它会把研究注意力引偏**：一个报 1.0 的指标会让项目以为某条链已经通了。

## 下次怎么做

1. **先问"这个指标在测什么任务"**，再做一次"最笨方法能不能拿满分"的检查（① 就是被这一步抓到的）。
2. **任何评分必须带独立留出**；拟合与评分不得使用同一批数据（②）。
3. **任何"高于随机"的声明必须与强盲基线比较**，而不是只与随机比较（③）。
4. **评估器要与被评估的实现同等对待**：它有版本、要审计、要留证据 —— 该仓自己写下的"接口与检查通过不等于模型已学会，也不证明最终目标必然实现"（`D:/贝叶斯大脑/README.md:10`）就是这条纪律。
5. **判死活要跑**：① 里"词频捷径全 0.000、位置均衡"看似排除了捷径，但**判死活短测未跑** ⇒ 未跑的部分必须写在结论里。

## 当时的现场证据

- ① 数字与判据：`C:/Users/<user>/.dsh/memory/topics/brain3-binding-accuracy-off-by-one-copy.md:11`；评估器实体 `D:/贝叶斯大脑/tools/binding_holdout.py`（17,759 B，已抢救）。
- ② 数字与判据：`C:/Users/<user>/.dsh/memory/topics/brain3-depth-prior-negative-result.md:11`。
- ③ 读数与地板：`C:/Users/<user>/.dsh/memory/topics/brain3-foundation-eval-ruler-caveats.md`。
- 项目自陈的适用边界：`D:/贝叶斯大脑/README.md:10`（"接口与检查通过不等于模型已学会"）、`:16`（"历史测试结果、旧 GPU 探针和旧训练状态均不授予当前训练资格"）。

## 反例 / 已被证伪的相关说法

- 本卡 status `falsified` = "这三类读数不许再当能力证据"。
- **"binding_accuracy=1.0 说明绑定成功"** —— 实测否（①）。
- **"depth 先验有效"** —— 实测否（②，事前无留出、prior−quota=0）。
- **"47.6% > 45.9% 随机 ⇒ 有基础能力"** —— 实测否（③，低于 51.4% strong blind floor）。