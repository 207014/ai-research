---
id: proj-ext-droot-nexmodels
title: D:/NexModels：已清空的「Nex 模型转换」工作区，只剩一份 IQ2_M 量化 dry-run 日志
type: project
status: archived
created: 2026-11-02
updated: 2026-11-02
summary: 实测**只有 1 个文件**：`temp/dry-iq2m.txt`(104,255 B) + 7 个空目录（archive/baseline/calibration/converted/research/source/temp）。**这里没有任何模型权重**（与"很可能是唯一权重"的预期相反）。那份日志是 llama.cpp 的量化 dry-run 输出，记录源模型为 `C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf` → 目标 IQ2_M，并列出该模型的完整 GGUF 元数据。
tags: [模型转换, 量化, gguf, 空目录, d盘, dry-run]
source_paths:
  - D:/NexModels
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "列出 NexModels 全部条目（7 目录 + 1 文件，其余为空）；读了 temp/dry-iq2m.txt 前 25/797 行（Vulkan 设备、llama_quantize 调用、GGUF 元数据键值）"
deletion_readiness: partial
what_would_be_lost: "若删掉：①`temp/dry-iq2m.txt`（104 KB / 797 行）——它是**唯一记录**「Nex N2.5 Mini 这个模型被计划量化成 IQ2_M」以及该模型完整元数据（架构/层数/专家数/许可/张量数）的现场文件；②7 个目录名本身是**流程骨架的证据**（archive/baseline/calibration/converted/research/source/temp）。按「② 原料能否拿回来」：**权重不在本目录**（源在 `C:\\aimx\\models\\nex\\`，那是 C 盘，不在本任务范围），所以本目录丢失的是**转换流程与元数据记录**，不是权重 ⇒ 判 partial（流程记录可重跑但历史输出不可复原）。"
references:
  - D:/NexModels/temp/dry-iq2m.txt:1-3（ggml_vulkan 发现 2 个设备：RX 6800 XT + Intel UHD 770）
  - D:/NexModels/temp/dry-iq2m.txt:6（`llama_quantize: calculating quantization size for 'C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf' as IQ2_M using 12 threads`）
  - D:/NexModels/temp/dry-iq2m.txt:7（`loaded meta data with 43 key-value pairs and 733 tensors ... version GGUF V3 (latest)`）
  - D:/NexModels/temp/dry-iq2m.txt:9-25（`general.architecture = qwen35moe`、`general.name = Nex N2.5 Mini`、`general.license = apache-2.0`、`block_count 40`、`context_length 262144`、`embedding_length 2048`、`head_count 16 / head_count_kv 2`、`rope.dimension_sections [11,11,10,0]`、`freq_base 1e7`、`rms_eps 1e-6`、`expert_count 256`、`expert_used_count 8`）
relations:
  - type: reused_in
    target: proj-ext-droot-aimx
    evidence: "dry-run 的源模型路径指向 `C:\\aimx\\models\\nex\\Nex-N2.5-mini-APEX-I-Nano.gguf`，而 `D:\\aimx` 下有 `tools/nex_model_converter` 与 `models/`（空）——即 Nex 模型转换线的主场在 aimx"
  - type: evidence_for
    target: know-ws-local-llm-40tps-selection
    evidence: "同一份日志 :1-3 输出 Vulkan 设备清单（RX 6800 XT + UHD 770），与选型卡「走 Vulkan、核显不干扰」的结论同源"
---

## 是什么

`D:/NexModels`：一个**按流程分目录的模型转换工作区**（archive / baseline / calibration / converted / research / source / temp），**当前已被清空** —— 实测只有 `temp/dry-iq2m.txt`(104,255 B)，没有权重、没有转换产物。

## ★ 原理（为什么这么做 / 机制是什么）

1. **目录名即流程**：`source → converted → baseline → calibration → research → archive` 是"拿到源模型 → 转换/量化 → 建立基线 → 量化档标定 → 研究记录 → 归档"的顺序；`temp` 放一次性探针输出。这是**把量化实验做成可回放流水线**的常见骨架。
2. **为什么先做 dry-run**：`llama-quantize` 在真正写盘前会先算"按该量化档需要多少体积/显存"（日志原文 `calculating quantization size`）。先 dry-run 再决定档位，是为了避免**量化到一半才发现装不进 16 GB 显存**——这与选型卡里"先算带宽÷体积、再实测"同源。
3. **元数据揭示限制**：`expert_count 256 / expert_used_count 8` ⇒ 这是 MoE（`qwen35moe` 架构），每 token 只激活 8 个专家，正对应本机"MoE 比稠密快 4.6 倍"的机制。

## ★ 怎么实现（方法、命令、参数、阈值）

- 工具链：llama.cpp（日志显示 `version: 0.5.0-dev (build 1, commit 2b129cc)`，MSVC 19.44.35228.0 构建），量化入口 `llama_quantize`。
- 本次调用（从日志反推）：源 `C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf` → 目标类型 **IQ2_M** → `12 threads`。
- dry-run 的判据：输出里 `calculating quantization size ... as IQ2_M` 与 `loaded meta data ... 733 tensors`；真正落盘会另外出现写文件与 `llama_model_quantize` 完成行（**本日志没有**，说明只是 dry-run）。
- 若要复现同类实验：对任一 GGUF 跑 `llama-quantize.exe <src.gguf> <dst.gguf> IQ2_M`（先 dry-run/估算体积，确认显存能装再落盘）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 唯一的现场依据就是那份 dry-run 日志（行号见上）。它同时给出了：llama.cpp 构建信息、Vulkan 设备清单、源模型完整元数据（43 个 kv、733 张量）。
- **没有参考文档/论文**：本目录里没有任何设计说明或来源登记文件（`research/`、`docs` 之类都是空的）⇒ **参考来源未记录**，只能从日志反推工具与参数。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**已清空/归档**（只剩 1 份日志 + 7 个空目录）。
- 读数：源模型元数据 43 个 kv、**733 tensors**、40 blocks、ctx 262144、emb 2048、heads 16/2、**experts 256/8**、license **apache-2.0**；量化目标 IQ2_M；dry-run 未落盘。
- 复算命令：`Get-ChildItem D:\NexModels -Recurse -File -Force | Measure-Object Length -Sum`（应得 1 文件 / 104,255 B）。
- **无转换产物读数**：没有生成任何 GGUF（本目录 0 个 .gguf）。

## 坑与教训

- **"目录名像项目"≠"里面有内容"**：`archive/baseline/converted/source` 这些名字会让人以为权重都在里面，实际全空 —— 本卡存在的意义就是**防止后人误判"这里有权重"**（Lead 的原假设"很可能是唯一权重"已被实测否定）。
- 源模型在 **C 盘** `C:\aimx\models\nex\`：说明这条线的主力工作区不在 D 盘，D 盘这里只是临时/归档位。

## 待办 / 可清理项

`cleanup_candidate: true`（**仅建议**）：7 个空目录 + 1 份 104 KB 日志，属可清理的残留。
`cleanup_reason`：目录全空、日志是 dry-run 输出（可重跑）；但删前应先把日志里的元数据（已内联在本卡 references 与正文）确认留存，以及确认 `C:\aimx\models\nex\` 的源模型仍在。