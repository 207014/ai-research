---
id: know-ws-model-card-reading
title: 怎么读社区模型卡：把「命名」当索引，把「转换卡」的数值质量字段当判据
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 以 8 份 HuggingFace 模型卡（7 份 DavidAU 融合系 + 1 份 Mantisec 转换卡）为样本的两条读法：①**命名即结构**——`Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU` 这类长名把基座、风格（Fable/Cold-Fusion）、混合编号（735/882）、审查状态（Heretic/Uncensored）、附加能力（NEO/NM/MTP/CODER-MAX）逐段编码；②**转换卡看数值质量四件套**——validation verdict、max abs logit diff、min cosine similarity、token agreement rate + Inf/NaN 扫描，并注意 license 是**继承自源模型**。
tags: [模型卡, huggingface, 量化, fp16, 命名约定, 选型]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/_dau_readmes
confidence: high
unread: false
material_only: true
extraction:
  read_level: partial
  files_read: 1
  notes: "Mantisec_Qwen3.8-27B-TURBO-FP16.md 全文 84 行读完；其余 7 份 DavidAU 卡（3.7 KB ~ 392 KB，合计约 718 KB）**只读文件名**，未开正文"
deletion_readiness: partial
what_would_be_lost: "8 份卡原文**已逐字保留**到 `code/ws-dau-readmes/`（8 文件 / 707.5 KB）；：它们是社区模型卡写法与命名惯例的样本集合；本卡只内联了「转换卡」的字段结构，7 份 DavidAU 融合卡的正文（含各自的基准与提示词建议）未进库。"
salvaged_code:
  - path: code/ws-dau-readmes/Mantisec_Qwen3.8-27B-TURBO-FP16.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/_dau_readmes/Mantisec_Qwen3.8-27B-TURBO-FP16.md
    source_sha256: 2a6bdfae4a1ee76d1253ebeb8e81b8926aaa6e0e62a035bec3835dbe9afcbcbe
    copied_at: 2026-11-02
reproduce: |
  1) 【原料再生】模型卡 = HuggingFace 仓库主页的 README：`https://huggingface.co/<owner>/<repo>`；本地文件名 `<owner>_<repo>.md` 即映射关系（本卡样本 8 份）。上游由卡内 `base_model:` 字段给出。
  2) 【读卡顺序（方法）】① 读文件名分段（命名即结构）→ ② 读 `base_model` 与 metadata 头部 → ③ 读 Conversion details 表（source model / source revision / requested vs effective strategy / tool+版本 / 转换时间 / 目标硬件）→ ④ 读 Numerical quality 表 → ⑤ 读 License 段。
  3) 【判据（转换卡的数值质量四件套）】token agreement ≥ **98.00%**（样本 99.80%，卡内写明 pass≥98.00%）｜Inf/NaN scan 必须 **passed**（no inf/nan）｜min cosine similarity 报出（样本 0.999265，**卡未给阈值**）｜max abs logit diff 只是参考（样本 1.675378），**不是判据** —— 原文写明 "generation agreement passed despite logit drift"。
  4) 【许可判据】`License: Inherited from the source model` ⇒ 转换卡**不带自己的许可**；合规必须回溯到源模型页核对条款。
  5) 【可复核性】聊天模板件在卡里逐项给出：repo=`peculiar-ragdoll/Qwen-Sharp-Chat-Templates`、revision=`fa3a1295882d31132770c156fced4e616b5db25d`、版本=`qwen3.8-froggeric-v22.4.0`、许可 Apache-2.0 ⇒ 可用 `--chat-template-repo/--chat-template-revision` 复现提示词渲染。
  6) 【契约说明】8 份卡副本仍在 `code/ws-dau-readmes/`（旧规则下的抢救，707.5 KB），保留但按新规则不作为必存项。

relations:
  - type: evidence_for
    target: know-ws-local-llm-40tps-selection
    evidence: "选型卡的候选池里有 `Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp` 这类被二次加工的产物；本卡给出读这类「转换/量化卡」的判据（数值质量四件套 + 许可继承）"
---

## 结论

**① 命名即结构（从 8 个文件名可读出的编码）**：

样本（`_dau_readmes/`，8 份，最大 392 KB）：

```
DavidAU_Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF.md   392 KB
DavidAU_Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-ULTRA-HERETIC-Uncensored-NM-DAU-NEO-MTP-GGUF.md 93 KB
DavidAU_Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-L-Uncensored-NM-DAU-NEO-MTP-GGUF.md            93 KB
DavidAU_Qwen3.8-27B-Cold-Fusion-GAIN-V1.1.md                                                        92 KB
DavidAU_Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU.md                   28 KB
DavidAU_Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-{ULTRA-HERETIC,L}-Uncensored.md       11.6 / 11.6 KB
Mantisec_Qwen3.8-27B-TURBO-FP16.md                                                                 3.8 KB
```

逐段含义（按出现顺序，同一作者的命名是**模块化拼接**）：

| 段 | 例 | 读法 |
|---|---|---|
| 基座 | `Qwen3.8-27B` | 上游底座（这里已是二次加工产物，不是官方卡） |
| 加速/结构标记 | `TURBO` / `TWIN-TURBO` | 作者自定的提速/双路标记 |
| 风格/融合来源 | `Fable` / `Cold-Fusion` | 融合配方名 |
| 混合编号 | `735-882` / `709` | 融合编号（同日不同编号即不同混合） |
| 变体强度 | `L` / `ULTRA-HERETIC` | 去审查（abliteration）强度档 |
| 审查状态 | `Heretic` / `Uncensored` | 是否去审查 |
| 附加能力 | `NM` / `DAU` / `NEO` / `CODER-MAX` / `MTP` / `GAIN` | 附加训练/机制/量化包装 |
| 落盘格式 | `GGUF` / `FP16` | 量化/精度（**GGUF 与 FP16 是不同产物**） |

**因此：同名不同后缀就是不同产物**——`...-NM-DAU-NEO-MTP-GGUF` 与 `...-NM-DAU`（无 GGUF）不是同一个下载目标。

**② 转换卡的数值质量四件套（`Mantisec_..._FP16.md:58-71` 原文）**：

| 字段 | 该卡的值 | 含义 |
|---|---|---|
| Validation verdict | **PASS** | 校验总判 |
| Validation method | `generate` | 用生成一致性校验，而非仅权重比对 |
| Max abs logit diff (vs. source) | **1.675378** | 允许有明显 logit 漂移 |
| Min cosine similarity (vs. source) | **0.999265** | 方向基本一致 |
| Token agreement rate | **99.80%**（判据 pass ≥ 98.00%） | 真正承重的指标 |
| Inf/NaN scan | passed（no inf/nan） | 溢出扫描 |

**关键读法**：这张卡自己写明"generation agreement passed **despite logit drift**"——即 **logit 差异大 ≠ 转换失败**；判据要落在 token agreement + Inf/NaN。转换策略也写清了：`range_checked`（**超出 FP16 有限范围的值直接拒绝而不是裁剪**），并把舍入误差记进 `bfsquish_conversion.json`；目标是 V100（Volta sm_70，无原生 BF16）。

**③ 许可与来源必须逐项确认**：卡里 `:7` 写 `base_model:`，`:84` 写 **"License: Inherited from the source model. Refer to the source model's license"** —— 转换卡**不带自己的许可**；要合规就得回溯到源模型。

## 成立条件与边界

- 适用：判断"这份社区产物是什么、可信到什么程度"。**不适用**于判断它在你的硬件上跑多快——那要用 `llama-bench` 实测（见 `know-ws-local-llm-40tps-selection`）。
- 边界：命名段是**作者私有的约定**，同一作者内部一致，跨作者不可类推；不同作者的 `TURBO`/`NEO` 含义可能完全不同。
- 边界：本卡只完整读了 1 份（Mantisec 转换卡，84 行）；7 份 DavidAU 融合卡的正文（各自基准与提示词建议）**未读**，其中的具体读数不能引用。

## 证据

- 转换细节表（`Mantisec_..._FP16.md:20-29`）：Source model / Source revision `latest` / Requested strategy `auto` / **Effective strategy `range_checked`** / Tool `bfsquish` v0.1.0 / Converted at `2026-09-13T11:57:16.487952+00:00` / Target hardware `NVIDIA V100 (Volta, sm_70)`。
- 复现命令（`:75-80` 原文）：
  ```bash
  bfsquish run \
    --model DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU \
    --output-dir ./out \
    --strategy auto
  ```
- 聊天模板件被单独声明并**逐项可复现**（`:39-52`）：来源 `peculiar-ragdoll/Qwen-Sharp-Chat-Templates`、解析到 revision `fa3a1295882d31132770c156fced4e616b5db25d`、模板版本 `qwen3.8-froggeric-v22.4.0`、许可 Apache-2.0，并给出 `--chat-template-repo/--chat-template-revision` 复现参数。
- vLLM warm-up profile 的边界写得很克制（`:54-56`）：**data-only and non-executable**、"runtimes may ignore or override its hints"、"does not select startup mode or failure policy"、**scope 仅文本**（不覆盖视觉/音频/多模态融合路径）。

## 反例 / 已被证伪的相关说法

- **「logits 差 1.67 说明转换不可信」**：该卡显示 token agreement 仍 99.80%，判据用的是后者。
- **「转换卡有自己的许可」**：明确不是，许可是继承的。
- **「名字里带 GGUF 的卡等同于原模型卡」**：不是，它是在原模型之上的一次容器化，需按 GGUF 的量化档位重新评估。