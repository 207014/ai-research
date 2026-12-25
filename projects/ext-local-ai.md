---
id: proj-ext-local-ai
aliases: [C:\aimodels, aimodels, C:/aimodels, C:/本地AI]
references:
  - "C:/本地AI/start_model.py:4-10,34-41（llama-server 路径、MODELS 映射、启动参数）"
  - "C:/本地AI/psi_lang/psi_lang_notebook.md:1-5（Ψ-lang 笔记本：正式家在 C:\\权重研究）"
  - "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF（下载对话记录：去查一下最新的千问4能在我本地电脑跑多快_2026-12-05_18-14.md:596；README 自述 unsloth quant）"
  - "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF（下载对话记录 :74460,74499；Q5_K_M 由 hf-mirror 下载）"
  - "C:/Users/<user>/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct（Qwen2.5-0.5B-Instruct 的 HF 缓存）"
title: C:\本地AI（=C:\aimodels）：Qwen4-35B / Qwen3.5-9B 本地推理模型仓 95.11 GiB
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: "实测 9,132 文件 / 102,120,994,782 B（95.11 GiB）：Qwen4-35B 三版 77.59 GB、Qwen3.5-9B 15.39 GB、Qwen2.5-0.5B 1.18 GB、llama.cpp 0.93 GB、psi_lang、start_model.py 与日志。C:\\aimodels 是指向这里的 Junction；旧 B0LM 资产已不在盘上。"
tags: [本地AI, qwen4, qwen3.5, gguf, llama.cpp, 模型服务, psi-lang, 原料]
source_paths:
  - C:/本地AI
  - C:/aimodels
  - C:/本地AI/start_model.py
  - C:/本地AI/psi_lang
  - C:/本地AI/psi_lang_notebook.md
  - C:/本地AI/llama.cpp
  - C:/本地AI/Qwen4-35B-A3B-GGUF
  - C:/本地AI/Qwen3.5-9B-GGUF
  - C:/本地AI/Qwen3.5-9B-tokenizer
  - C:/本地AI/Qwen2.5-0.5B-Instruct
  - C:/本地AI/server_qwen4-pq.log
  - C:/本地AI/server_35b_kb.log
confidence: high
unread: false
material_only: true
extraction:
  read_level: partial
  files_read: 7
  notes: "2026-12-18 复核：读 start_model.py 全 60 行；读 psi_lang_notebook.md 头 30 行与 grep 命中、psi_lang/psi_lang_notebook.md 头尾；读 server_qwen4-pq.log 头 40 + 尾 50 并统计 148 条 tg、读 server_35b_kb.log 关键行(311 行)；列全 39 个 psi_lang 文件、全部模型分片精确字节、llama.cpp git 状态/版本。**未读** psi_lang 里 18 个 tools 的正文、llama.cpp 源码正文、两份日志全文（只读头尾与统计）。旧版 2026-11-02 的 B0LM 资产原目录已不在盘上（code/ext-local-ai 存 80 文件 / 609,697 B）。"
deletion_readiness: partial
what_would_be_lost: "**2026-12-18 现场**：旧 C:\\本地AI 的 B0LM 报告/题集/工具已**不在盘上**（reports/ spec/ tools/ patches/ _diag/ embeddings/ archive/ 全部不存在）；只剩 2026-11-02 抢救的 80 文件 / 609,697 B 在 code/ext-local-ai/（含 _MANIFEST-sha256.tsv）。**现目录是模型服务根**：删它即失去 95.11 GiB 权重与运行时，其中可重建/可下部分：Qwen2.5-0.5B-Instruct←Qwen/Qwen2.5-0.5B-Instruct（HF 缓存实存）、Qwen4-35B-A3B 的 GGUF←unsloth/Qwen4-35B-A3B-GGUF（下载对话记录 :596）、Qwen3.5-9B-Q5_K_M←unsloth/Qwen3.5-9B-GGUF（:74460/:74499），llama.cpp 可由 ee4671584… + code/ext-local-ai/llama.cpp-local-changes.patch 复原（未验 DOM）。**不可直接下载的自研衍生件**：`Qwen4-35B-A3B-GGUF/UD-IQ4_XS-PQ-BF16/`（25.64 GB，PQ 字典压缩）、`UD-IQ4_XS-WSP/`（25.64 GB，WSP）、`Qwen3.5-9B-GGUF/千问9B-增强版.gguf`（9.95 GB，迁移版）——需从 `C:\\权重研究` 的脚本（现已入 code/proj-ext-weight-research 的 archive：pq_*.py / wsp_*.py / psi_transfer_35b_9b.py 等）重做，未验证端到端可复现。"
salvaged_code:
  - code/ext-local-ai/_MANIFEST-sha256.tsv
  - code/ext-local-ai/reports/泛化能力测试电池.md
  - code/ext-local-ai/reports/K4_泛化实测结果.md
  - code/ext-local-ai/reports/推理设计_v1.md
  - code/ext-local-ai/reports/总纲-完整记录.md
  - code/ext-local-ai/reports/方案登记册.md
  - code/ext-local-ai/reports/决策记录与推荐.md
  - code/ext-local-ai/reports/设计待办清单.md
  - code/ext-local-ai/reports/互补验证实验_表示能力.md
  - code/ext-local-ai/reports/T1_35b_report.md
  - code/ext-local-ai/reports/T2_crosslayer.md
  - code/ext-local-ai/reports/T3_tech_recon.md
  - code/ext-local-ai/reports/T4_lowmem_plan.md
  - code/ext-local-ai/tools/gen_items.py
  - code/ext-local-ai/tools/validate_items.py
  - code/ext-local-ai/tools/gen_score.py
  - code/ext-local-ai/tools/gen_score_zh.py
  - code/ext-local-ai/tools/gen_probe.py
  - code/ext-local-ai/patches/aimx-llamacpp-uncommitted.patch
  - code/ext-local-ai/spec/gen/items_T1.jsonl
  - code/ext-local-ai/spec/gen/items_T2.jsonl
  - code/ext-local-ai/spec/gen/items_T3.jsonl
  - code/ext-local-ai/spec/gen/items_T4.jsonl
  - code/ext-local-ai/spec/gen/items_T5.jsonl
  - code/ext-local-ai/spec/gen/items_T6.jsonl
  - code/ext-local-ai/start_model.py
  - code/ext-local-ai/psi_lang_notebook.md
  - code/ext-local-ai/llama.cpp-local-changes.patch
  - code/ext-local-ai/llama.cpp-local-status.txt
  - code/ext-local-ai/logs/server_qwen4-pq.log
  - code/ext-local-ai/logs/server_35b_kb.log
  - code/ext-local-ai/logs/llama-version.h
  - code/ext-local-ai/logs/ggml-version.h
  - code/ext-local-ai/psi_lang/psi_lang_notebook.md
  - code/ext-local-ai/psi_lang/tools/fourier_program_demo.py
  - code/ext-local-ai/psi_lang/tools/grok_lang_demo.py
  - code/ext-local-ai/psi_lang/tools/grok_permodel_edit.py
  - code/ext-local-ai/psi_lang/tools/grok_program.py
  - code/ext-local-ai/psi_lang/tools/opus_parse.py
  - code/ext-local-ai/psi_lang/tools/psi_ceiling.py
  - code/ext-local-ai/psi_lang/tools/psi_circuit_reverse.py
  - code/ext-local-ai/psi_lang/tools/psi_clean_write.py
  - code/ext-local-ai/psi_lang/tools/psi_compiler.py
  - code/ext-local-ai/psi_lang/tools/psi_compose.py
  - code/ext-local-ai/psi_lang/tools/psi_general_lang.py
  - code/ext-local-ai/psi_lang/tools/psi_induction.py
  - code/ext-local-ai/psi_lang/tools/psi_reverse.py
  - code/ext-local-ai/psi_lang/tools/psi_superposition.py
  - code/ext-local-ai/psi_lang/tools/psi_vocab.py
  - code/ext-local-ai/psi_lang/tools/qwen_circuits.py
  - code/ext-local-ai/psi_lang/tools/qwen_induction.py
  - code/ext-local-ai/psi_lang/tools/qwen_lesion.py
  - code/ext-local-ai/psi_lang/evidence/grok_lang/program.json
  - code/ext-local-ai/psi_lang/evidence/grok_lang/result.json
  - code/ext-local-ai/psi_lang/evidence/grok_permodel/result.json
  - code/ext-local-ai/psi_lang/evidence/grok_program/program.json
  - code/ext-local-ai/psi_lang/evidence/grok_program/result.json
  - code/ext-local-ai/psi_lang/evidence/opus_circuit/alignment.npz
  - code/ext-local-ai/psi_lang/evidence/opus_circuit/circuit_meta.json
  - code/ext-local-ai/psi_lang/evidence/opus_circuit/translation_circuit.psii
  - code/ext-local-ai/psi_lang/evidence/psi_ceiling/result.json
  - code/ext-local-ai/psi_lang/evidence/psi_circuit/result.json
  - code/ext-local-ai/psi_lang/evidence/psi_clean_write/result.json
  - code/ext-local-ai/psi_lang/evidence/psi_compiler/result.json
  - code/ext-local-ai/psi_lang/evidence/psi_general_lang/result.json
  - code/ext-local-ai/psi_lang/evidence/psi_reverse/recovered.psii
  - code/ext-local-ai/psi_lang/evidence/psi_reverse/unknown_weights.npz
  - code/ext-local-ai/psi_lang/evidence/psi_superposition/result.json
  - code/ext-local-ai/psi_lang/evidence/qwen_circuits/circuit_census.json
  - code/ext-local-ai/psi_lang/evidence/qwen_induction/induction_heads.json
  - code/ext-local-ai/psi_lang/evidence/qwen_induction/lesion.json
reproduce: |
  A. 启动服务（照 start_model.py，60 行）：
     1) `python C:\本地AI\start_model.py` 看用法；`python start_model.py qwen4-original` 或 `qwen4-pq` 启动（脚本先 Stop-Process llama-server，等 2 s）。
     2) SERVER = `C:\aimodels\llama.cpp\build\bin\Release\llama-server.exe`；ROOT = `C:\aimodels\Qwen4-35B-A3B-GGUF`；PORT=8099。
        模型：qwen4-original → `UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`（原版字典 IQ4_NL）；
              qwen4-pq → `UD-IQ4_XS-PQ-BF16\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`（BF16 压缩字典，省 6.4G）。
     3) 参数：`-m <path> --alias <name> -ngl 99 --n-cpu-moe 28 -fa on -ctk q8_0 -ctv q8_0 -c 278528 -t 4 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 4 --cache-reuse 256 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --parallel 1 --host 0.0.0.0 --port 8099`。
     4) 判据：脚本轮询 `http://127.0.0.1:8099/health` 最多 90 次×2 s=180 s；输出 `就绪! PID=…`；日志写 `C:\aimodels\server_<name>.log`；base_url=http://localhost:8099/v1，api_key=EMPTY，浏览器 http://localhost:8099。
  B. 取回基础权重（名字+大小已实测）：
     - Qwen2.5-0.5B-Instruct（19 文件/1.18 GB）：`huggingface_hub.snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir=r"C:\aimodels\Qwen2.5-0.5B-Instruct", allow_patterns=["*.json","*.safetensors","*.txt","tokenizer*","*.model"])`（重查到的原脚本 C:\权重研究\_archive_20261210_c_tmp\qwen4\dl_qwen.py；全局 HF 缓存 models--Qwen--Qwen2.5-0.5B-Instruct 实存）。
     - Qwen4-35B-A3B GGUF：`unsloth/Qwen4-35B-A3B-GGUF`（HF/ModelScope 同名），UD-IQ4_XS 两 shard 20,516,282,464 + 11,520,258,240 B（下载对话记录中 unsloth 文档 :596 与 modelscope 页面确认）。
     - Qwen3.5-9B GGUF：`unsloth/Qwen3.5-9B-GGUF` 的 `Qwen3.5-9B-Q5_K_M.gguf` 6,577,841,376 B（记录 :74460/:74499，hf-mirror URL）。
     - Qwen3.5-9B-tokenizer（4 文件：tokenizer.json 12,807,982 / vocab.json 6,722,759 / merges.txt 3,353,259 / tokenizer_config.json 16,710）：从 Qwen3.5-9B 仓库取 tokenizer 文件。
     - 不能用下载复原的三个自研衍生件：`UD-IQ4_XS-PQ-BF16`（25.64 GB）、`UD-IQ4_XS-WSP`（25.64 GB）、`千问9B-增强版.gguf`（9,947,047,136 B）：到 `code/proj-ext-weight-research/_archive_20261210_c_tmp/qwen4/` 找 `pq_*.py`、`wsp_*.py`、`psi_transfer_35b_9b.py`/`write_transfer_gguf.py` 重建；判据：原文件大小的分片：PQ/WSP part1 20,516,282,464 + part2 5,120,246,144；增强版 9,947,047,136 B。
  C. 重建 llama.cpp：上游 git（本机 origin `https://atomgit.com/gh_mirrors/ll/llama.cpp`，HEAD ee4671584cbb7da8a281e7ee846c61083fb63f58，2026-12-02）→ 应用 `code/ext-local-ai/llama.cpp-local-changes.patch`（86 文件，2470+ / 1692−；未跟踪 9 文件另列于 llama.cpp-local-status.txt）→ MSVC/CMake 构建（build/bin/Release，含 ggml-vulkan.dll 43,358,208 B、llama-server.exe 等）。版本：LLAMA 1.1.0-dev commit ee46715，GGML 1.1.1 commit ee46715-dirty。
  D. psi_lang：`C:\本地AI\psi_lang` 39 文件 = psi_lang_notebook.md（16,338 B）+ tools/18 个 py + evidence/13 目录（含 grok_full.pt 218,190、program.json 等）；已逐字入 code/ext-local-ai/psi_lang/。正式家是 `C:\权重研究`，见 `proj-ext-weight-research`。
relations:
  - type: reused_in
    target: proj-ext-weight-research
    evidence: "proj-ext-weight-research 卡 references 与 what_would_be_lost 引用 `C:/aimodels/Qwen4-35B-A3B-GGUF/...`、`C:/aimodels/Qwen3.5-9B-tokenizer/tokenizer.json`；C:/本地AI/psi_lang/psi_lang_notebook.md:3-5 写『正式家 C:\\权重研究』"
  - type: evidence_for
    target: know-ext-icl-generalization-battery
    evidence: "旧版 2026-11-02 抢救的题集/报告在 code/ext-local-ai/spec/gen/items_T1..T6.jsonl（294 条）与 reports/、_diag/（本卡 salvaged_code 仍列）；原卡曾以此为证据"
---

## 是什么

`C:\本地AI`（**`C:\aimodels` 是指向它的 Junction**，实测 LinkType=Junction）现在是 **本地大模型推理的模型仓 + llama.cpp 工作树 + psi_lang 研究快照**。2026-12-18 实测 **9,132 文件 / 102,120,994,782 B / 95.11 GiB / 2,030 目录**。

| 项 | 文件数 | 字节 | 内容 |
|---|---:|---:|---|
| `Qwen4-35B-A3B-GGUF/` | 6 | 83.31 GB（77.59 GiB） | 3 个变体×2 shard：`UD-IQ4_XS`（20,516,282,464 + 11,520,258,240）、`UD-IQ4_XS-PQ-BF16`（20,516,282,464 + 5,120,246,144）、`UD-IQ4_XS-WSP`（同 PQ 字节） |
| `Qwen3.5-9B-GGUF/` | 2 | 16.52 GB | `千问9B-增强版.gguf` 9,947,047,136 + `Qwen3.5-9B-Q5_K_M.gguf` 6,577,841,376 |
| `Qwen2.5-0.5B-Instruct/` | 19 | 1.18 GB | safetensors（988,097,824）+ config/tokenizer 等；带 `.cache/huggingface` |
| `llama.cpp/` | 9,058 | 0.93 GB | git 工作树（origin atomgit 镜像，HEAD `ee4671584…`，有 86 个文件的本地改动+9 个未跟踪文件）+ `build/bin/Release`（ggml-vulkan.dll 43,358,208 B 等） |
| `psi_lang/` | 39 | — | psi_lang_notebook.md（16,338 B）+ `tools/`18 个 py + `evidence/`13 目录（含 .pt/.npz/.psii 小文件） |
| `Qwen3.5-9B-tokenizer/` | 4 | 0.02 GB | tokenizer.json 12,807,982 / vocab 6,722,759 / merges 3,353,259 / tokenizer_config 16,710 |
| `psi_lang_notebook.md`（根） | 1 | 43,185 | 511 行，2026-12-04 起 |
| `start_model.py` | 1 | 2,599 | 60 行，启动 qwen4-original / qwen4-pq 到 8099 |
| `server_qwen4-pq.log` | 1 | 123,243 | 1,034 行；16K? 不——n_ctx_slot=278528 |
| `server_35b_kb.log` | 1 | 34,991 | 311 行；UD-IQ4_XS，n_ctx_slot=16384，port 8097 |
| `slots/` | 0 | 0 | 空 |

**⚠ 2026-12-18 复核发现**：2026-11-02 版卡里的「B0LM 评测与数据工程资产根」（12,225 文件 / 2,193 py / 27 md：reports/、spec/、tools/、patches/、_diag/、embeddings/、archive/）**在 `C:\本地AI` 下已全部不存在**（`Test-Path C:\本地AI\reports`=False）。只剩当时抢救进 `code/ext-local-ai/` 的 **80 文件 / 609,697 B**（reports 12、spec 7、tools 42、patches 3、_diag 15、_MANIFEST-sha256.tsv）以及 `code/ext-local-ai` 里本轮新加的 47 文件。旧卡的结论仍见 `know-ext-icl-generalization-battery`。

## ★ 原理（它为什么这么做 / 机制是什么）

1. **ASCII 路径别名**：llama.cpp 读不了中文路径，所以 `C:\aimodels` 建了 **Junction → C:\本地AI**（旧版 T1 报告：`C:/aimodels -> C:/本地AI`，两者指向同一目录）；`start_model.py` 的 `SERVER`/`ROOT` 也全写 `C:\aimodels\...`。
2. **llama.cpp 是改过的 fork**：`git log -1` = `ee467158… Wed Dec 2 18:46:17 2026 +0100 jinja: use bitmask for input marking (#33553)`，origin `https://atomgit.com/gh_mirrors/ll/llama.cpp`；`git status` 4,833 行（4,824 M + 9 ??），`git diff --numstat` 86 文件（+2470/−1692）——涉及 `src/models/qwen4exp.cpp`（79+2）、`gguf-py/gguf/constants.py`、Vulkan shader `mul_mat_vecq*.glsl/*.comp`/`ssm_scan*.comp`、`ggml-quants.c`(+77) 等，即 **Qwen4 架构与 Vulkan 后端改动**。`llama-version.h`: LLAMA 1.1.0-dev / commit ee46715；`ggml-version.h`: 1.1.1 / ee46715-dirty。
3. **35B 三个变体的关系（研究产物）**：`UD-IQ4_XS` 是 **unsloth Dynamic 的原版**（两 shard，shard2 含 Engram）；`PQ-BF16` 是 **PQ 字典压缩**（把 11.5→5.12 GB 的 engram? 见 notebook line 24-25：「PQ 字典压缩 11.5→5.12GB（BF16 直压，relRMSE 31%），硬数学 A/B 零能力损失」）的第二分片从 11,520,258,240 B 缩为 5,120,246,144 B；`WSP` 是权重空间编辑变体（大小同 PQ）。→ 三者不是等价的下载品，PQ/WSP 是自研改件。
4. **Qwen3.5-9B 的「增强版」是迁移版**：notebook 说 `psi_embed_transfer.py` 把 Qwen3.5-9B(dim4096)→Qwen2.5-0.5B(dim896)；`psi_transfer_35b_9b.py` + `write_transfer_gguf.py` 是转移/写 GGUF 的脚本；对话记录说 9.95GB 的 transfer 版被改名为 `千问9B-增强版.gguf`（原版 Q5_K_M 6.58 GB）→ 亦为自研衍生。
5. **启动脚本的取舍参数**：`--n-cpu-moe 28`（把部分 MoE 专家放 CPU）、`-ot per_layer_token_embd=CPU`（Engram/PLE 表在 CPU）、`-c 278528`、`-fa on` + q8_0 KV、`--spec-type draft-mtp --spec-draft-n-max 4`（MTP 草稿，+20%）、`--load-mode mmap --lazy-mode on`、`--parallel 1` —— 均为 16 GB RX 6800 XT 上跑 35B 的取舍。日志证实实际加载。
6. **日志读法**：`server_qwen4-pq.log` 见证 PQ 变体：加载 `...UD-IQ4_XS-PQ-BF16\Qwen4...00001-of-00002.gguf`、创建 MTP draft context、n_slots=1、n_ctx_slot=278528、`cache_reuse is not supported by this context` 被禁用、`listening on http://0.0.0.0:8099`。`server_35b_kb.log` 见证原版：UD-IQ4_XS，n_ctx_slot=16384，port 8097，加载时 W 报 blk.40.* unused tensors（被忽略）。

## ★ 怎么实现（方法、命令、参数、阈值）

**启动（`start_model.py` 全 60 行）**：
- `python C:\本地AI\start_model.py`（无参打印用法）；`python start_model.py qwen4-original` / `qwen4-pq`。
- 先 `Get-Process llama-server | Stop-Process -Force` 并 `time.sleep(2)`；`subprocess.Popen(cmd, stdout=log, stderr=STDOUT)`；日志 `C:\aimodels\server_<name>.log`；
- 轮询 `http://127.0.0.1:8099/health`（timeout 2 s）**最多 90 次 × sleep 2 s**，就绪打印 PID；超时打印提示。
- 接口：base_url `http://localhost:8099/v1`，api_key `EMPTY`，model=`<name>`，浏览器 `http://localhost:8099`。
- 关键参数：`-ngl 99 --n-cpu-moe 28 -fa on -ctk q8_0 -ctv q8_0 -c 278528 -t 4 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 4 --cache-reuse 256 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --parallel 1 --host 0.0.0.0 --port 8099`。
- 两个模型映射：`qwen4-original` → `UD-IQ4_XS/...00001-of-00002.gguf`（原版字典 IQ4_NL），`qwen4-pq` → `UD-IQ4_XS-PQ-BF16/...00001-of-00002.gguf`（BF16 压缩字典，省 6.4G）。

**日志读数（复算）**：
- `server_qwen4-pq.log`：1,034 行；0.00→1300.22（1300 s≈21.7 min）；`release:` 96 次；`n_gen = … tg = … t/s` 共 **148 行**；tg min **6.30**、max **29.74**、mean **11.50**、中位 **10.16** t/s（含长任务下降段，是混合负载日志，**不是受控 benchmark**）；`W` 警告 9 条、无 `E` 行；加载到 model loaded 用 11.58 s；`n_ctx_slot=278528`。
- `server_35b_kb.log`：311 行；加载 UD-IQ4_XS，`n_threads=4`，`n_ctx_slot=16384`，port **8097**；model loaded；尾任务 9335 时 tg ~26.4 t/s（日志读数，不作 benchmark）。
- 两个日志都已逐字入 `code/ext-local-ai/logs/`。

**psi_lang**（18 个 tools）：`psi_ceiling.py`、`psi_circuit_reverse.py`、`psi_clean_write.py`、`psi_compiler.py`、`psi_compose.py`、`psi_general_lang.py`、`psi_induction.py`、`psi_reverse.py`、`psi_superposition.py`、`psi_vocab.py`、`fourier_program_demo.py`、`grok_lang_demo.py`、`grok_permodel_edit.py`、`grok_program.py`、`opus_parse.py`、`qwen_circuits.py`、`qwen_induction.py`、`qwen_lesion.py`；evidence 包括 `qwen_circuits/circuit_census.json`(20,559 B)、`qwen_induction/induction_heads.json`(2,339 B)、`grok_lang/grok_full.pt`(218,190 B) 等。笔记本开头：目标「把模型权重当代码读/写/改，建一整套权重编程语言」；起始 2026-12-04；硬件 i5-13600K/32GB/RX 6800 XT 16GB（Vulkan）；正式家 `C:\权重研究\`（tools/18 脚本，evidence/13 目录）——本目录是其中一个快照。

## ★ 参考了什么

- `C:/本地AI/start_model.py`（llama-server 路径、模型映射、全部参数；唯一一手启动凭证）。
- 模型来源（本轮在 HF 下载对话记录与新卡 references 中查到）：Qwen4-35B-A3B-GGUF = `unsloth/Qwen4-35B-A3B-GGUF`（https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF；ModelScope 同名页面 :1845 存在）；Qwen3.5-9B-Q5_K_M = `unsloth/Qwen3.5-9B-GGUF`（:74460/:74499，hf-mirror URL）；Qwen2.5-0.5B-Instruct = `Qwen/Qwen2.5-0.5B-Instruct`（HF 缓存目录实存）；tokenizer = Qwen3.5-9B 仓库文件。
- llama.cpp：origin atomgit 镜像；HEAD commit `ee4671584cbb7da8a281e7ee846c61083fb63f58`；本地 diff 存 `code/ext-local-ai/llama.cpp-local-changes.patch`。
- psi_lang：`C:/权重研究/psi_lang_notebook.md`（2.26 MB）与 `C:/权重研究/tools/*` 是本家的对应件（见 `proj-ext-weight-research`）。
- 外部参考：unsloth 文档 https://unsloth.ai/docs/models/qwen4 （记录 :489, :594-596，UD-IQ4_XS 起步、24GB 设备推荐）；无独立论文。

## ★ 完成了什么（状态 + 可复算读数）

- 状态：**在用/停着待起**（两个 log 是 12-04~12-05 的运行记录；模型与 tokenizer 是 12-06 前的布局；`slots/` 空）。
- 读数：9,132 文件 / 102,120,994,782 B / 2,030 目录（`Get-ChildItem C:\本地AI -Recurse -File -Force | Measure-Object Length -Sum`）；`C:\aimodels` Junction → `C:\本地AI`。
- 日志读数见上（148 条 tg，min 6.30 / median 10.16 / mean 11.50 / max 29.74；96 次 release；`server_35b_kb` 16,384 ctx、port 8097）。
- 模型字节精确：见上表。
- llama.cpp：86 文件改动（+2470/−1692），9 个未跟踪文件；版本头已存。
- 已入 `code/ext-local-ai` 共 **127 文件 / 1,819,326 B**（旧 80 + 新 47）。

## 到哪一步（事实层 · 2026-12-18 实读）

- 顶层：`llama.cpp/`→0.93 GiB；`psi_lang/`→39 文件；`Qwen2.5-0.5B-Instruct/`→19；`Qwen3.5-9B-GGUF/`→2；`Qwen3.5-9B-tokenizer/`→4；`Qwen4-35B-A3B-GGUF/`→6；`slots/`→0；根文件 4 个。
- 2026-11-02 旧资产已不在盘上；被谁删/移到哪未记录。
- 旧 `embeddings/` 两个 gguf（bge-m3-Q8_0 634,553,760 B 与 bge-small-zh-v1.5-f16 47,886,240 B）与 `_diag/hidden27b_arith.npz` 50,824,594 B 也**不在现目录**（旧卡曾列）。

## 怎么重新拿回来 / 可还原口径（SCHEMA §8.1）

1. **基础权重**：按 `reproduce` 里的 HF 仓库名与文件名重下；判据 = 各分片的精确大小（见上）。**未逐文件核对下载后 SHA-256**（本轮未算），重下后应比对文件大小与 GGUF 头。
2. **llama.cpp**：`git clone` → `checkout ee467158…` → `git apply code/ext-local-ai/llama.cpp-local-changes.patch`；9 个未跟踪文件见 `llama.cpp-local-status.txt`（如 `models/templates/Qwen4-35B-A3B.jinja` 11,373 B、`ggml/.../ssm_scan_cm2.comp` 等）需另从原树取，补丁不含。
3. **自研衍生权重**：`PQ-BF16` / `WSP` / `千问9B-增强版` 不能直接下载，只能从 `code/proj-ext-weight-research` 里的 archive 脚本（pq_*.py/wsp_*.py/psi_transfer_35b_9b.py）重建；**该路径未实测**，故判 `partial`。
4. **psi_lang 研究**：code 里已有 39 文件；`C:\权重研究` 的主本（`proj-ext-weight-research`）本轮由同事归档。
5. **旧 B0LM 资产**：仅 code/ext-local-ai 的 80 文件；原路径已消失（没有做到"原样可重取"的路径，因为不知道去了哪）。

## 关键代码

```python
# start_model.py（60 行，原文见 code/ext-local-ai/start_model.py）
SERVER = r"C:\aimodels\llama.cpp\build\bin\Release\llama-server.exe"
ROOT = r"C:\aimodels\Qwen4-35B-A3B-GGUF"
MODELS = {
    "qwen4-original": (os.path.join(ROOT, "UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"), "原版字典(IQ4_NL)"),
    "qwen4-pq":       (os.path.join(ROOT, "UD-IQ4_XS-PQ-BF16", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"), "BF16压缩字典(PQ,省6.4G)"),
}
PORT = 8099
cmd = [SERVER, "-m", path, "--alias", name, "-ngl", "99", "--n-cpu-moe", "28", "-fa", "on",
       "-ctk", "q8_0", "-ctv", "q8_0", "-c", "278528", "-t", "4", "-ub", "1024",
       "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--cache-reuse", "256",
       "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
       "--parallel", "1", "--host", "0.0.0.0", "--port", str(PORT)]
```

## 坑与教训

1. **`C:\本地AI` 的内容已不是 2026-11-02 的东西**：旧卡的 B0LM 评测资产（12,225 文件）已从盘上消失，只剩 code 拷贝。**不能把旧卡当现状**——本卡已按 2026-12-18 实测重写；旧内容的知识见 `know-ext-icl-generalization-battery` 与 code/ext-local-ai/{reports,spec,tools,_diag}。
2. **`C:\aimodels` 是 Junction，不是复制**：测大小别把 C:\本地AI 与 C:\aimodels 相加（会重复计 95 GiB）。同理 `D:\aimodels` 是另一个真实目录（Qwen3-VL-32B），**不是**这个别名。
3. **中文路径**：llama.cpp 读不了 `C:\本地AI`，必须走 `C:\aimodels`；`start_model.py` 也全用 C:\aimodels。
4. **llama.cpp 是 dirty 的 86 文件分支**：只用官方 zip 会丢掉 Qwen4 支持与 Vulkan 改动。必须保留 diff（已入 code）。`git status` 还有 4,824 个 M 多为模式/行尾噪声——`git diff --numstat` 才是真实改动 86 文件。
5. **不要用日志的 tg 当 benchmark**：148 条 tg 中位数 10.16 t/s 的样本混着长上下文/长生成任务，从 6.3 到 29.7 都出现过；受控读数要看单独 benchmark。
6. **`server_35b_kb.log` 加载时报大量 `blk.40.* unused tensor -- ignoring`**：是 GGUF 里多余 tensor 被忽略的警告，非致命；同日志还说明它用的是 **UD-IQ4_XS 原版** 16K ctx / 8097。
7. **旧计划里 `C:\本地AI` 还曾是 L0 外壳的记忆/研究根**（bendiAI 总计划表 :360 提到 `C:/scratch/cni-x-proto/memory/prod-l3.db`）——本轮复核 only 模型在，旧的评测脚本目录已没。不要假定历史路径都还在。

## 待办 / 可清理项

- **若用户要腾 95 GiB**：可删的可重建部分包括 `Qwen4-35B-A3B-GGUF/UD-IQ4_XS`（32.04 GB）、`Qwen3.5-9B-GGUF/Qwen3.5-9B-Q5_K_M.gguf`（6,577,841,376 B）、`Qwen2.5-0.5B-Instruct`（1.18 GB）、`llama.cpp/build`（可重编）；**但** PQ-BF16 / WSP / 千问9B-增强版三个衍生件不是下载品（约 25.64+25.64+9.95 GB），且 `proj-ext-weight-research` 的整链可复现性本轮未验证。**本卡不判 ready；建议先确认这三件可否舍弃，或补验证重建路径后再删。**
- **旧 B0LM 资产**已经不在盘上，卡里的 80 文件是仅存副本；`_MANIFEST-sha256.tsv` 可验证。
- 小清理候选：`__pycache__/`、重复的 HF cache（Qwen2.5 `.cache` 内有 268,184,513 B 的 `.incomplete` 残留文件）。
