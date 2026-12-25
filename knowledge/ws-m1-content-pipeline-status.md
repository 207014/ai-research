---
id: know-ws-m1-content-pipeline-status
title: M1 内容脑状态：75% 完成的核心通路、三个缺口与「语义层/结构层」token 分工
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: M1（内容脑）核心路径完成 75%：screen 环境接入 object + relation 两个 producer、text 环境只接 object（无几何来源故不伪造关系）、结构化抑制从「工作区可见」修到「动作读出可见」、跨经历 composition identity 稳定、动作语义数值坍塌已修（提交 76283fe）。三个缺口：跨模态关系迁移（需先做设计审计）、候选级 APL 抑制（明确封存，禁全局偏置冒充）、内容可塑性消费者（归属未定）。关键口径是 token 三层分工：semantic_tokens 管当前读出，composition_identity_tokens 管跨经历分组，composition_digest 不消费抑制结果。
tags: [小梦, M1, 内容脑, producer, 稀疏组合, 抑制, 状态报告]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/M1-状态分析报告-20261004.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "M1-状态分析报告-20261004.md 全文 508 行读完（§0 执行摘要、§1 已完成、§2 缺口、§3 计划、§4 风险、§5 结论）；原文已逐字保留在 code/ws-xiaomeng-docs/"
deletion_readiness: partial
what_would_be_lost: "原文已逐字保留；本卡内联完成度表、缺口与风险，但 §3.3 的「如果审计通过需要改的 5 个文件」清单只保留了要点。"
salvaged_code:
  - path: code/ws-xiaomeng-docs/M1-状态分析报告-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/M1-状态分析报告-20261004.md
    source_sha256: 8f4abb7cf97f3971cd2a3e6389e2500e6c465e795713b7c4e45ffb77632724b3
    copied_at: 2026-11-02
relations:
  - type: evidence_for
    target: proj-ws-xiaomeng-docs
    evidence: "报告 :5 自述工作目录 C:/AI/新版小梦；:426-436 给出逐项能力与文件位置的可复核表"
  - type: depends_on
    target: know-ws-xiaomeng-runtime-architecture
    evidence: "M1 的 producer 接入点是 `brain_kernel_content_producers()`，消费方是契约表里的 ContentRepresentation 栏"
  - type: led_to
    target: exp-ws-tanh-numeric-collapse
    evidence: "报告 :141-183 记录 76283fe 的数值坍塌修复及其「破坏旧 checkpoint、需重训」的代价"
---

## 结论

**M1 完成度：核心路径 75%，存在 1 个关键设计缺口需审计决策**（报告 `:438` 原文）。

**已完成（§1）**：

| 项 | 事实 | 位置 |
|---|---|---|
| screen object + relation producer | `VisionObjectFactProducer(namespace="screen-vision-object-producer")` + `VisionRelationFactProducer(enabled=True)` | `screen/production_body.py:820-834` |
| text object producer | `TextMathObjectProducer` 挂载；**无 relation producer**（"text身体没有几何来源，不伪造空关系"） | `text/production_body.py:2784-2802` |
| 跨经历 composition identity | `semantic_tokens()` 含动态值；`composition_identity_tokens()` **排除** capture 值/opaque ref/identity confidence；`composition_digest()` 只消费稳定 token | `content_encoder.py` |
| 结构化抑制进入动作读出 | 修前：液态路径已 `SparseExpansion.expand() → StructuredInhibition.apply()`，但 `BoundedActionReadout._composed_vector()` 只做稀疏展开 ⇒ **工作区看到抑制后支持、动作读出仍看到抑制前支持**，抑制无法影响候选分数 | `readout.py` |
| 关系进入组合读出 | 路径钉死：`ObjectFactBundle → VisionRelationFactProducer → StructuredContentEnvelope → DeclaredObservationContentEncoder → SparseExpansion/StructuredInhibition → LiquidThought/BoundedActionReadout`；审计结论「**无断线**」 | §1.3 |
| 动作语义数值坍塌修复 | 提交 `76283fe`（见 `exp-ws-tanh-numeric-collapse`） | `action_semantics.py:95-99` |

**三层 token 分工（最能复用的一条口径，§1.3:129-132 原文）**：

- `semantic_tokens()`：关系的**当前几何数值与端点状态** → 供**当前内容读出**；
- `composition_identity_tokens()`：**排除** opaque ref / 数值 / capture 信息，只保留 ordinal / kind / version / unit / 属性名 → 供**跨经历结构分组**；
- `composition_digest()`：**不消费抑制结果**。

这条分工的价值：同一对象在移动、重识别或数值变化后，composition digest 保持稳定（replay 能把 support 与 holdout 聚到同一结构身份），同时当前读出仍能看到动态值变化。

**三个缺口（§2）**：

1. **跨模态关系迁移（🚫 未实现，需设计审计）**：`composition identity` 仍包含 `feature source` 与 `producer contract`，text body 没有真实几何 relation producer ⇒ **不同模态不会自动共享同一结构身份**。取舍是"保留了 provenance 隔离，代价是跨模态迁移未实现"。设计挑战：screen 的 spatial 关系（left-of/above/near）与 text 的 semantic 关系（operator-operand/term-in-expression）**本质不同**，强行统一可能导致概念混乱。项目表要求**先审计"能否在不破坏 provenance 隔离的前提下共享结构身份"，再决定是否施工**。
2. **候选级 APL 抑制（🚫 明确封存）**：项目表声明"**不能用全局偏置冒充**"；边界是——禁止用全局偏置伪装候选级抑制、禁止在 readout 或调用处打补丁绕过；何时解封未指定。
3. **内容可塑性消费者（🚫 未实现，边界未明）**：组合已进入动作读出，但**内容学习机制尚未接通**；归属（M1 尾部 / M1+ / M2）未定。

## 成立条件与边界

- **fail-closed 决策原则**（§4.1 与 §5.2 原文）："**无法证明 provenance 安全时，选择保持边界**——这是正确的质量保障，不是风险。"两条设计风险都被判"发生概率：高"：provenance 隔离与跨模态身份的矛盾、模态中立语义的定义难度。
- **设计审计的硬性要求**（§3.2）：2 天 deadline，结论必须是"可施工"或"保持边界"，**不接受"再研究""待定""可能"**；若否决则 M1 按当前完成度收口并转 M2/M3/M4。
- **技术风险**：`action_semantics` 修复**已破坏旧 checkpoint**，任何进一步修改 composition identity 也会破坏 checkpoint ⇒ 每次修复都要重训，M7 验收延后；规避策略是"在 M1 施工期接受 checkpoint 重置，但必须在 M7 前稳定合同，集中完成 M1 所有修正以避免多次重训"（§4.2 风险3）。
- 不推进项（§3.5）：候选级 APL、内容可塑性消费者、M5.1（M1 未完成前 blocked）、M7（同）。

## 证据

- 状态表逐项带「证据 / 文件位置」两列（`:426-436`），例如"真实 relation producer ✅ screen 🚫 text无几何 —— 证据=代码+测试，位置=`screen/production_body.py:832`、`当前状态.md §12.47`"。
- 修前/修后对照（`:98-106` 原文）：修前 `_composed_vector()` 只执行稀疏展开 → 抑制影响不到候选分数；修后"从同一 `SparseExpansion` 合同推导确定性 `StructuredInhibition`；`max_support`、pair 预算、抑制配置纳入 readout model digest；固定组合项、缓存、bilinear 教学都消费抑制后向量"，且**没有增加候选级 APL 偏置、没有把结构边伪装成固定分数**。

## 反例 / 已被证伪的相关说法

- **「抑制已经接进读出」**：修前不成立——工作区层接上了，**读出层没有**（这是一次"看起来接线完成"的假接线，靠审计发现）。
- **「text 也该接一个 relation producer 保持对称」**：明确否决——text 没有几何来源，接空关系就是伪造。
- **「跨模态迁移只是工程工作量问题」**：不是，它是**设计缺口**；在无法证明 provenance 安全之前不允许施工。