---
id: proj-ext-droot-aimx
title: D:/aimx：Nex 模型线的 llama.cpp Vulkan 分支构建工作区（docs/scripts/runtime/logs/tools）
type: project
status: paused
created: 2026-11-02
updated: 2026-11-02
summary: 实测 9,598 文件 / 967.57 MB。这是一条**自建 llama.cpp（Vulkan）分支 + Nex 模型部署**的工作区：`src/llama.cpp`（自带 .git，pack 约 38 MB）、`build/llama-vulkan`（含 `bin/Release/ggml-vulkan.dll` 45.3 MB 与 ggml-vulkan 的 `.comp.cpp/.obj` 编译中间件）、8 份 docs（`nex-*-plan`、`xiaomeng-nex-fusion-plan`、`extreme-local-deployment-plan` 等）、12+ 个 scripts（`bench_nex.py`、`hf_range_download.py`、`hf_curl_range_parallel.py`、`start-nex-*.ps1`）、成组的 `runtime/launch-nex-speed0-b{256,1024,2048,4096}.cmd`（批大小实验）、`logs/` 里十余份 `nex-mixed-*.log`。
tags: [llama.cpp, vulkan, nex模型, 构建, 部署, d盘]
source_paths:
  - D:/aimx
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 0
  notes: "列出 aimx 全部子目录与主要文件清单（docs 8 份、scripts 20+、runtime 15+、logs 12+、tools），读了文件名与体积；**未打开任何 docs/logs/src 正文**，因此「原理」面只写文件结构能支撑的部分，其余标未读"
deletion_readiness: partial
what_would_be_lost: "若删掉：①`src/llama.cpp`（带 .git，含 38 MB pack）——自建分支的历史与补丁；②`build/llama-vulkan` 的构建产物（`ggml-vulkan.dll` 45.3 MB 等）与编译中间件；③8 份 docs（本地化/压缩/功能迁移等计划，合计约 70 KB 文本）与 20+ 个脚本（含 HuggingFace 分段下载器 `hf_range_download.py`/`hf_curl_range_parallel.py`、`bench_nex.py`）；④`runtime/` 的批大小实验配置与 `dsh-prefix.json`(62 KB)；⑤`logs/` 里十余份 `nex-mixed-*.log`（其中两份 >140 KB）。按「② 原料能否拿回来」：llama.cpp 上游可重下，但**这个分支的改动与 docs 里的计划不可再生** ⇒ 判 partial（核心文本可抢救，二进制构建可重建）。"
references:
  - D:/aimx/docs/nex-root-principles-report.md（7,855 B）
  - D:/aimx/docs/nex-b0lm-function-transfer-plan.md（9,921 B）
  - D:/aimx/docs/nex-activation-functional-compression-static-plan.md（10,423 B）
  - D:/aimx/docs/nex-n25-pro-localization-plan.md（6,564 B）
  - D:/aimx/docs/xiaomeng-nex-fusion-plan.md（8,486 B）
  - D:/aimx/docs/xiaomeng-optimization-integration.md（4,718 B）
  - D:/aimx/docs/extreme-local-deployment-plan.md（16,775 B）
  - D:/aimx/docs/dsh-desktop-integration.md（2,010 B）
  - D:/NexModels/temp/dry-iq2m.txt:6（源模型路径 `C:\\aimx\\models\\nex\\Nex-N2.5-mini-APEX-I-Nano.gguf` —— 说明转换线的主场在 `C:\\aimx`）
relations:
  - type: depends_on
    target: proj-ext-droot-nexmodels
    evidence: "NexModels 的 dry-run 日志指向 `C:\\aimx\\models\\nex\\...`，而 aimx 下有 `tools/nex_model_converter` 与空的 `models/` —— 两者是同一条 Nex 模型转换/部署线的两端"
  - type: reused_in
    target: know-ws-local-llm-40tps-selection
    evidence: "aimx 的构建产物是 Vulkan 后端（`build/llama-vulkan/bin/Release/ggml-vulkan.dll`），与选型卡「本机只能走 llama.cpp Vulkan」的结论同向"
  - type: evidence_for
    target: proj-ws-dsh-plugins
    evidence: "`docs/dsh-desktop-integration.md`(2,010 B) 与 `runtime/dsh-prefix.json`(62,320 B) 表明 aimx 侧做过 DSH 桌面集成；与本地插件系同属 DSH 改造面"
---

## 是什么

`D:/aimx`：**一条围绕 Nex 模型的本地部署/转换线**，自带 llama.cpp 的 Vulkan 构建与一批计划文档。9,598 文件 / 967.57 MB。

| 子目录 | 实测要点 |
|---|---|
| `src/llama.cpp` | 自带 `.git`（pack ~38 MB）⇒ 是**分支/克隆**，不是一次性下载 |
| `build/llama-vulkan` | `bin/Release/ggml-vulkan.dll` 45,296,128 B；`ggml/src/ggml-vulkan/mul_mm.comp.cpp` 90 MB 级中间件、`.obj` 20 MB 级 |
| `docs/` | 8 份计划文档，合计约 70 KB（见 references） |
| `scripts/` | 20+：`bench_nex.py`、`hf_range_download.py`、`hf_curl_range_parallel.py`、`make_aimx_fast_preset.py`、`start-nex-auto/-memory-gateway/-mixed.ps1`、`check-local.ps1`、`agent-health.ps1`、`run-agent.ps1`（另有 `start-nex-mixed.ps1.b4096-experiment-backup`） |
| `runtime/` | `launch-nex-speed0-b{256,1024,2048,4096}.cmd` 四档批大小 + 同名空 log + `dsh-prefix.json` 62,320 B |
| `logs/` | 12+ 份 `nex-mixed-20260927-*.log`（最大 165,110 B）+ `nex-gguf-read.log`(170,277 B) + `nex-cli-modelinfo.log`(20,460 B) |
| `tools/` | `nex_model_converter/`、`inspect_xiaomeng_b0lm.py`(4,125 B) |
| `models/` | **空**（权重不在这里） |

## ★ 原理（为什么这么做 / 机制是什么）

**未读 → 只写文件结构能支撑的部分**：

1. **自建构建而不是用官方 zip**：`src/llama.cpp` 带 `.git` + `build/llama-vulkan` 有完整编译中间件 ⇒ 这条线**改过 llama.cpp 源码并自己编译**（对应 `docs/nex-activation-functional-compression-static-plan.md` 这类"静态压缩/功能迁移"计划）。为什么：官方预编译包不含自定义算子/量化策略，只能自编。
2. **批大小是这台 16 GB 卡上的核心旋钮**：`runtime/` 里 `b256/b1024/b2048/b4096` 四档 `speed0` 实验配置直接对应"KV 与吞吐的取舍"，用**成组配置文件**而不是命令行参数，说明做过系统性的扫描。
3. **下载器是自写的分段/并行实现**：`hf_range_download.py` 与 `hf_curl_range_parallel.py` 说明当时面对的是**大文件断点/多线程下载**问题（与选型卡里"ModelScope 31.4 MB/s vs HF 直连 1.4 MB/s"的镜像选择同源）。
4. **`agent-health.ps1`/`run-agent.ps1`/`dsh-prefix.json`** 表明这条线还接了 **DSH 桌面集成**（`docs/dsh-desktop-integration.md`），即把本地模型当 DSH 的后端之一。

## ★ 怎么实现（方法、命令、参数、阈值）

- 构建：`build/llama-vulkan/` 下 CMake 产物（MSVC）；产物 `bin/Release/ggml-vulkan.dll`。
- 启动：`runtime/launch-nex-speed0-b{256,1024,2048,4096}.cmd`（四档批大小）与 `scripts/start-nex-{auto,memory-gateway,mixed}.ps1`；**具体参数未读**（要照抄须打开这些 .cmd/.ps1）。
- 基准：`scripts/bench_nex.py`（未读）。
- 量化：`tools/nex_model_converter/`（配合 `NexModels` 的 dry-run 日志，目标 IQ2_M）。
- **阈值未读**：本卡没有给出任何"多少 tok/s 算通过"的读数（这些应在 logs 里，未读）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- 本目录自带 8 份计划文档（文件与体积见 references）——**它们就是这条线的设计依据**，但**正文未读**，所以只能登记存在性，不能转述内容。
- 与 `D:/NexModels` 的 dry-run 日志互指（源模型在 `C:\aimx\models\nex\`）。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**paused/部分保留**（有构建产物与实验配置，`models/` 已空）。
- 读数：9,598 文件 / 967.57 MB；`ggml-vulkan.dll` 45,296,128 B；docs 8 份；`runtime/` 四档批大小配置；`logs/` 十余份 nex-mixed 日志（最大 165 KB）。
- 复算：`Get-ChildItem D:\aimx -Recurse -File | Measure-Object Length -Sum`。
- **无能力读数**：本卡**不含**"Nex 模型跑出多少 tok/s / 多少准确率"的结论（logs 未读）。

## 坑与教训

- `runtime/*.log` 全是 **0 字节**（`launch-nex-*.log`）⇒ 当时的实验日志**没有落盘**，真正的内容在 `logs/nex-mixed-*` 里 —— 若按 `runtime/` 找证据会得到空文件。
- `scripts/start-nex-mixed.ps1.b4096-experiment-backup` 这种"备份后缀"文件说明当时做过**就地改配置再备份**的操作（与 `exp-ws-inplace-patch-single-source` 同源的习惯）。

## 待办 / 可清理项

`cleanup_candidate: false`。可删性上限受两件事限制：①`src/llama.cpp` 的分支改动没有导出为 patch；②8 份 docs 未读、未内联。若要提升，先做：`git -C D:\aimx\src\llama.cpp format-patch`（导出改动）+ 把 docs 读进卡。