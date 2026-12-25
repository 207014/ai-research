---
id: know-ws-brain3-param-budget-and-gates
title: Brain3 参数构成真相：1.5B 里 68% 是词表接口，思考主干只有约 0.49B
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 实测参数清单：总 1,547,664,204 参数中 `encoder.embedding` 524M + `lm_head` 524M ≈ **68%**，真正思考主干（卷积 encoder + pre/query/context_memory + liquid + 认知扩容 + 塑料神经元）约 **0.49B**。附当前 checkpoint 的五个关键标量与两条前向路径的精确数据流；其中 `recall_gate=11.158` 已饱和（该门失去决策作用）。
tags: [brain3, 参数, 架构, 前向, checkpoint, 实测]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-research/MODEL_WHOLE_PICTURE_20261024.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/brain3-research/PROJECT_MEMORY.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "MODEL_WHOLE_PICTURE_20261024.md 读前 90/186 行（参数表、标量、两条前向路径、记忆三路径全在这段）；PROJECT_MEMORY.md 读前 80/325 行（用户核心要求、训练状态、模型事实、语料总账、已批准决策、已废弃说法）"
deletion_readiness: partial
what_would_be_lost: "两份原文未逐字保留（brain3-research 体积 93 GB，本轮只读了头部）；本卡内联了参数表、标量与两条数据流，但 MODEL_WHOLE_PICTURE 后 96 行（训练改了什么、下一步主干）与 PROJECT_MEMORY 后 245 行（长期记忆细节）未进库。"
relations:
  - type: evidence_for
    target: proj-ws-brain3-research
    evidence: "MODEL_WHOLE_PICTURE_20261024.md:3 自述「按当前代码 + 当前 checkpoint 实测重写」，:16-34 是本工作区里唯一的参数级实测清单"
  - type: reused_in
    target: proj-ws-neuron-lab
    evidence: "neuron_lab/REPORT.md:63-67 讨论能否把新细胞群接进这一主干（当前 1.55B checkpoint 载入不了新细胞群），依赖本卡的参数与结构事实"
  - type: caused_by
    target: exp-ws-docs-drift-from-code
    evidence: "MODEL_WHOLE_PICTURE_20261024.md:34 直接给出「0.5B 思维体」这一实测结论，纠正了把 1.5B 当思考容量的常见误读"
---

## 结论

1. **参数构成**（`MODEL_WHOLE_PICTURE_20261024.md:18-34` 实测表，总 **1,547,664,204**）：

| 模块 | 代码位置 | 规模（约） | 作用 |
|---|---|---|---|
| `encoder.embedding` | `encoder.py:40` | 128k×4096 ≈ **524M** | token 地址；copy/bank 的 V 来源 |
| `encoder.convs` / `residual_convs` | `encoder.py:45-58` | 6 层 + 5 残差 | 严格因果局部特征 |
| `encoder.proj` | `encoder.py:59` | 512→4096 | 回公共宽度 |
| `pre1` / `pre2` | `block_lm.py:374-375` | 2×4096² ≈ 33.6M | 逐位置非线性 |
| `query` | `block_lm.py:376` | 16.8M | 状态→检索地址 |
| `context_memory.{key,value,output}` | `context_memory.py:40-42` | 3×16.8M ≈ 50M | 动态 K/V bank 与检索投影 |
| `liquid.drive` + `tau` | `liquid.py:51-52` | 4×4096² ≈ 67M | 四路融合 + 自适应 tau |
| `cognitive_expansion` | `block_lm.py:391-394` | 2×(4096→16384→4096) ≈ **268M** | 内部思考容量（公共状态仍 4096） |
| `lm_head` | `block_lm.py:396-402` | 128k×4096 ≈ **524M**（rank 0 = 满秩） | 语言/推理共用输出头 |
| `cognitive_stop_head` | `block_lm.py:414` | 4096×4 | 0 可停 / 1 自检 / 2 复制门 / 3 每问记忆门 |
| `self_correction` | `block_lm.py:415-416` | 4096→64→4 | 头部零输出非线性修正 |
| `plastic` | `block_lm.py:417`（`PlasticNeuronPopulation` 272） | in 2048×16384 + out 4096×2048 + recur 2048² ≈ 46M | 可生长神经元 |
| `homeostasis_gain` | `block_lm.py`（2026-10-24 新增） | 1 | 连续状态稳态拉力（零出生） |

→ **原文结论（:34）**：模型不是「1.5B 的胖子思考」，而是**「1B 词表接口 + 0.5B 思维体」**。

2. **当前 checkpoint 的五个标量**（`:36-42`，云端实测；checkpoint = `global_step 2,060,988` / `seen_tokens 7.97B`，是 127b 连续回路课的产物，**不是最佳记忆 checkpoint**，最佳是 `brain3.clause_v1.pt`）：

| 标量 | 值 | 含义 |
|---|---|---|
| `address_logit_scale` | 2.5836 | 检索温度 |
| `recall_gate` | **11.158** | σ≈1.0 → **已饱和：长期召回注意力永远全量混入，这个门现在没有决策作用** |
| `homeostasis_gain` | **0.00055** | ≈0，稳态拉力基本没学开 |
| `plastic.active` | 2048 | 塑料神经元全部激活 |
| `growth_gate` / `cognitive_growth_gate` / `address_repair_gate` | 全部 **1.0** | 扩容与迁移保护门全开 |

## 成立条件与边界

- **多拍数据流**（`:52-79` 原文）：`K = key(token_emb[s])`、`V = value(emb[s+1])`；每拍 `scores = query·Kᵀ·logit_scale`（因果掩码）→ `mem = context_memory.output(attn·V)` → `after = liquid(state, content, mem, sync) + mem` → `+cognitive_expansion` → `+plastic` → `-= homeostasis_gain·(after - history_mean)` → `self_logit = cognitive_stop_head + self_correction` → 写回状态；**每拍都 `lm_head(state)` 出 `depth_logits`（anytime 读出，最后一拍=最终 logits）**。
- **copy 通道**：`copy_probs` 由 state × 召回 values 的相似度在 copy ids 上散射，`gate = σ(self_logit[ch2])`，`mixed = (1-gate)·vocab + gate·copy`。**复制成功 ≠ 理解成功**。
- 边界：标量随 checkpoint 变化，引用时须写明 step（本卡全部来自 step 2,060,988）。

## 证据

- 原文逐行来源见上表「代码位置」列（`MODEL_WHOLE_PICTURE_20261024.md:18-34`）。
- 与本机 `PROJECT_MEMORY.md:37-38` 的独立描述一致：「1.5B 参数、128k 词表、ThoughtState 4096、卷积通道 512、RF 4097、2×(4096→16384→4096) gate=1.0、塑料神经元池 2048（接管门=0）」，一次 tick 的顺序二者吻合。

## 反例 / 已被证伪的相关说法

- **「1.5B 参数都能用来思考」**：错，68% 在词表接口（`:34`）。
- **「存在唤回门控，模型在决定要不要回忆」**：当前 checkpoint 下**不成立**——`recall_gate` 饱和，σ≈1.0（`:38`）。
- **「稳态项在起作用」**：`homeostasis_gain ≈ 0.00055`，基本没学开（`:39`）。