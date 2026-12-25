---
id: proj-ext-droot-ai-xiaomeng-brain
title: D:/ai/xiaomeng_brain：CPU 亲和/Vulkan 变体基准实验室 + 5 份 VLM 权重 + 崩溃转储（10.55 GB）
type: project
status: archived
created: 2026-11-02
updated: 2026-11-02
summary: 实测 8,003 文件 / 10,551.96 MB。内容是**同一台机器上为 llama.cpp 做变体基准**：12 个构建变体目录（`b10286-{ivybridge,sse42,x64}`、`llama-b10211`、`llama-b10285-{cpu,stack8}`、`official-b10286-cpu`、`llvm-openmp`、`variant-exp`、`test-variant{,2}`）、5 份模型权重（Qwen2.5-VL-7B-Q4_K_M **4.68 GB**、mmproj-F16 1.35 GB、qwen2.5-0.5b-instruct-fp16 1.27 GB、qwen2.5-1.5b-q4_k_m 1.12 GB、qwen2.5-0.5b-q4_k_m 0.49 GB）、`dumps/`（含 `llama-cli.exe_260806_005904.dmp` **1.19 GB**）、`py312/` 与一批探针脚本（`affinity_mask.py`、`affinity_test.py`、`bench_final.py`、`brain_text.py`、`brain_vision.py`、`check_size.py`）与 `crash_full.log`(77,580 B)。
tags: [llama.cpp, cpu亲和, vulkan, vlm, 基准, 崩溃转储, d盘]
source_paths:
  - D:/ai/xiaomeng_brain
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 0
  notes: "列出全部顶层目录与文件（含 5 个 GGUF 与 1.19 GB 转储的精确字节数、脚本名与 crash_full.log 体积）；**未打开任何脚本/日志正文**，故「原理」面只写目录结构与文件名能支撑的部分，其余标未读"
deletion_readiness: partial
what_would_be_lost: "若删掉：①**5 份 GGUF 权重（合计约 9 GB）**，其中 Qwen2.5-VL-7B-Q4_K_M 4.68 GB 是本机少见的 7B 级 VLM 权重；②**12 个 llama.cpp 变体构建目录**（CPU 指令集/亲和/OpenMP 的对照实验环境）——这是"为什么某些变体更稳/更快"的物证；③`dumps/llama-cli.exe_260806_005904.dmp` **1.19 GB** 崩溃转储与 `crash_full.log`(77 KB)：崩溃现场不可再生；④探针脚本（亲和掩码、基准、文本/视觉入口）。按「② 原料能否拿回来」：权重可从上游重下（**但 URL 未记录**），变体构建可重建（**但必须知道当时改了哪些编译开关**），崩溃现场**不可再生** ⇒ 判 partial。"
references:
  - D:/ai/xiaomeng_brain/crash_full.log（77,580 B，崩溃现场，未读）
  - D:/ai/xiaomeng_brain/dumps/llama-cli.exe_260806_005904.dmp（1,191,490,135 B，Windows 崩溃转储）
  - D:/ai/xiaomeng_brain/affinity_mask.py（1,383 B）/ affinity_test.py（1,047 B）（CPU 亲和探针，未读）
  - D:/ai/xiaomeng_brain/bench_final.py（2,256 B）/ bench_test.py（1,549 B）/ bench_final.log（665 B）（基准脚本与结果，未读）
  - D:/ai/xiaomeng_brain/brain_text.py（884 B）/ brain_vision.py（1,508 B）（文本/视觉入口探针，未读）
  - D:/ai/xiaomeng_brain/check_size.py（981 B）
relations:
  - type: reused_in
    target: know-ws-local-llm-40tps-selection
    evidence: "目录名 b10286-{ivybridge,sse42,x64}、llama-b10285-{cpu,stack8}、official-b10286-cpu 是**构建变体对照**，正是「在 16 GB A 卡上找出可用组合」这条选型工作的现场"
---

## 是什么

`D:/ai/xiaomeng_brain`：8,003 文件 / **10,551.96 MB** 的**本地 VLM/llama.cpp 变体实验场** —— 同一个 llama.cpp 被编译成多种 CPU 指令集/亲和/OpenMP 变体，配套 5 份权重与崩溃现场。

| 类别 | 实测 |
|---|---|
| 构建变体（12 个目录） | `b10286-ivybridge`、`b10286-sse42`、`b10286-x64`、`llama-b10211`、`llama-b10285-cpu`、`llama-b10285-stack8`、`official-b10286-cpu`、`llama.cpp`、`llvm-openmp`、`py312`、`test-variant`、`test-variant2`、`variant-exp` |
| 权重（5 份） | `models/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` **4,683,072,384 B**；`models/mmproj-F16.gguf` 1,354,163,040 B；`models/qwen2.5-0.5b-instruct-fp16.gguf` 1,266,425,696 B；`models/qwen2.5-1.5b-q4_k_m.gguf` 1,117,320,736 B；`models/qwen2.5-0.5b-q4_k_m.gguf` 491,400,032 B |
| 崩溃现场 | `dumps/llama-cli.exe_260806_005904.dmp` **1,191,490,135 B**；`crash_full.log` 77,580 B |
| 探针脚本 | `affinity_mask.py`、`affinity_test.py`、`bench_final.py`、`bench_test.py`、`brain_text.py`、`brain_vision.py`、`check_size.py` |

## ★ 原理（为什么这么做 / 机制是什么）

**未读脚本与日志 → 只写结构可支撑的机制判断**：

1. **为什么要"指令集/亲和/OpenMP 变体对照"**：同一份 llama.cpp 在不同 CPU 指令集（sse42 / x64 / ivybridge）与线程绑定（affinity）下，**内存带宽与 NUMA/超线程争用**会显著改变 MoE 模型的速度——这正是 `b10286-{sse42,x64,ivybridge}` 与 `affinity_*.py` 同时存在的原因（机制细节**未读**，不作断言）。
2. **为什么留 1.19 GB 崩溃转储**：Windows 的 `.dmp` 能还原原生调用栈；`llama-cli.exe_260806` 这个命名说明崩溃发生在 **llama-cli**（而非 server），与 `crash_full.log` 配对即"现场 + 日志"两份证据。
3. **为什么这里放 7B VLM 而 `D:/models` 放 3B VLM**：16 GB 显存下 7B-Q4 需要更激进的量化/更细的显存规划，属"上限探测"实验组。

## ★ 怎么实现（方法、命令、参数、阈值）

- 变体构建：12 个目录即 12 套构建产物（`llama-b10285-stack8` 这种命名暗示栈/线程栈大小被调过）。
- 基准：`bench_final.py` / `bench_test.py`，结果 `bench_final.log`（665 B）——**未读**。
- 亲和：`affinity_mask.py` / `affinity_test.py`——**未读**（这是本目录最可能含"为什么变体更快"的关键脚本）。
- 崩溃排查入口：`crash_full.log` + `dumps/*.dmp`。
- **阈值未读**：本卡不含任何 tok/s 判据。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 现场文件 7 项（行号/体积见 references），全部**只登记未读**。
- **没有设计文档**：本目录看不到 README/计划文档 ⇒ 「参考来源未记录」；能确认的只有"权重来自 Qwen 系（文件名给出模型名与量化档）"，**上游仓库 URL 未记录**。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**已停用/留档**（12 个变体并存，说明实验结束后未清理）。
- 读数：8,003 文件 / 10,551.96 MB；5 份权重合计约 **8.91 GB**（4,683,072,384 + 1,354,163,040 + 1,266,425,696 + 1,117,320,736 + 491,400,032 B）；崩溃转储 1.19 GB；`crash_full.log` 77,580 B。
- 复算：`Get-ChildItem D:\ai\xiaomeng_brain -Recurse -File | Measure-Object Length -Sum`。
- **无能力读数**：没有本卡的吞吐/精度结论。

## 坑与教训

- **1.19 GB 的转储占了这个目录最大单体空间的三分之一以上**，却只对应一次崩溃 —— 这类文件最容易在"清理"时被顺手删掉，而它恰恰是**不可再生的现场**。
- 12 个变体目录并存会让"当前用哪套"无法判断：本卡不臆断，只登记存在。

## 待办 / 可清理项

`cleanup_candidate: false`。要提升可删性，先做两件事：①读 `affinity_*.py` 与 `bench_final.log`，把"哪个变体、什么参数、什么读数"内联；②记录 5 份权重的上游与量化档。