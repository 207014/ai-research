---
id: proj-ext-root-autodl
title: C:\root\autodl-tmp\corpus_sft——两份小 jsonl（算术竖式思维链 sm_arith＋m1_full_v2）
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "C:/root/autodl-tmp/corpus_sft 两个 jsonl：sm_arith 1.38MB 算术竖式思维链（'544+2292等于多少？'→'位0:4+2+0=6(进0)…结果:2836'），m1_full_v2 21KB 指令-回答。来源脚本未记录；已复制到 assets/（sm_arith.jsonl、m1_full_v2.jsonl）。"
tags: [语料, 算术, 思维链, sm_arith, autodl, C盘root]
source_paths:
  - C:/root/autodl-tmp/corpus_sft
  - C:/root/autodl-tmp/corpus_sft/sm_arith/sm_arith.jsonl
  - C:/root/autodl-tmp/corpus_sft/m1_full_v2/m1_full_v2.jsonl
confidence: medium
unread: false
material_only: true
reproduce: "原始生成脚本未找到（来源未记录）；唯一副本已逐字存 D:/知识库/assets/sm_arith.jsonl 与 D:/知识库/assets/m1_full_v2.jsonl（自 C:/root/autodl-tmp/corpus_sft 复制）。要从头重造只能按格式自行生成：instruction='a+b等于多少？'，output 为逐位竖式（位0:个位相加+进位…结果:xxx）。"
extraction:
  read_level: partial
  files_read: 2
  notes: "读两个 jsonl 的前 2 行样本与文件字节数；未逐行读全量。"
deletion_readiness: partial
what_would_be_lost: "原文件已逐字复制进 assets/（sm_arith.jsonl 1.38MB、m1_full_v2.jsonl 21KB）；删原目录不丢。来源/生成脚本本就不在盘上。"
---

## 是什么

`C:\root\autodl-tmp\corpus_sft`（1.3 MB，2 文件）：

| 文件 | 大小 | 内容（首行样本） |
|---|---|---|
| `sm_arith\sm_arith.jsonl` | 1,380,352 B | `{"instruction": "544+2292等于多少？", "output": "位0:4+2+0=6(进0) 位1:4+9+0=13(进1) 位2:5+2+1=8(进0) 位3:0+2+0=2(进0) 结果:2836"}` —— 算术竖式思维链（逐位进位） |
| `m1_full_v2\m1_full_v2.jsonl` | 21,676 B | `{"instruction": "1×7是多少？", "output": "1×7=7（1乘任何数=它本身，1 只是 1 个，不是连加次数）。"}`；另有 `"几个 1 加起来是 2？"` 等 —— 指令-回答式数学教学语料 |

## ★ 原理 / ★ 怎么实现 / ★ 参考了什么

- 来源与生成脚本未记录（`C:\root` 只有 `autodl-tmp\corpus_sft` 两层目录，无 README/脚本）。
- 形态看是**面向算术训练的合成语料**：`sm_arith` 是"逐位相加+进位"的解题链（`位0/位1/.../结果`），`m1_full_v2` 是指令-回答。
- 参考来源未记录。

## ★ 完成了什么

- 实测：`C:\root` 共 2 文件 / 1,306,690 B；已复制进 `D:\知识库\assets\sm_arith.jsonl`（1.32 MiB）与 `assets\m1_full_v2.jsonl`（0.02 MiB）。

## 坑与教训

- 只有样本级阅读；未验证内容质量/去重/是否被其他项目引用。
- 原路径在 `C:\root`（非项目根），容易被清理遗漏；已入库。

## 待办 / 可清理项

- 可删原目录（已入 assets）。
