---
id: know-ext-vulkan-persistent-expert-page-executor
title: Vulkan 设备本地 MoE 专家分页执行器——分层落地计划、layer-full 门与三阶段探针
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: mimo.patch / master-plan.patch / mimo.py 读出的实现口径：分层流水线（Layer0 分页→device-local hidden→attention tail→top-k 路由→8 专家常驻 bank→384 专家 page lookup），runtime_ready=false 直到末阶段闭合；--layer-full 门只收一个有界 MoE 层。
tags: [Vulkan, MoE, 专家分页, 持久化执行器, SPIR-V, 编译实物]
source_paths:
  - C:/AI/master-plan.patch
  - C:/AI/mimo.patch
  - C:/AI/mimo.py
  - C:/AI/tmp_spv_audit
confidence: medium
unread: false
references:
  - C:/AI/master-plan.patch:2  （*** Add File: D:/NexModels/research/mimo-v2.6/docs/master-execution-plan-v1.md ⇒ 计划原件在 D:\NexModels\research\mimo-v2.6\docs\，**该目录现已不存在**）
  - C:/AI/mimo.patch:1-5  （diff 头：a/D:\NexModels\research\mimo-v2.6\exact-runtime-prototype\vulkan_device_local_cross_dispatch_sync_probe.cpp → b/C:\AI\mimo.cpp）
  - C:/AI/mimo.py:2-11  （探针自述：device-local cross-dispatch 同步，**不是 70 层运行时**）
  - C:/AI/mimo.py:34  （命名契约 mimo-artifact-naming-contract-v1.json；**该文件不在盘上**）
  - C:/AI/tmp_mimo_report.txt  （MiMo-V2.6 报告：hybrid-SWA 架构）
extraction:
  read_level: partial
  files_read: 5
  notes: "读 mimo.patch 前 45 行、master-plan.patch 前 40 行、mimo.py 前 75 行、tmp_mimo_report.txt 前 80 行、目录说明.txt 全文；**未读** mimo.cpp(286 KB) 正文与 tmp_spv_audit 的 .dis 正文"
deletion_readiness: partial
what_would_be_lost: "若删掉这些文件，会永久失去：(1) **计划原件**（`master-plan.patch` 里的 `master-execution-plan-v1.md`）—— 它记录的**分层落地顺序与唯一入口清单**是这条线唯一的路线图，**原树 `D:\NexModels\research\mimo-v2.6\` 已不在盘上**（本卡实测：`D:\NexModels` 全树只剩 **1 个文件**）；(2) `mimo.patch` / `mimo-layer2.patch` / `mimo_runner.patch` —— **唯一能重建 `--layer-full` 门等改动的补丁**；(3) `mimo.py`(127,283 B) 与 60+ `.obj`、`tmp_spv_audit/*.dis`（编译与反汇编实物）。本卡已逐字抢救 `mimo.py` + 3 个补丁 + `lookup.spv.txt`（见 `proj-ext-mimo-mxfp4-vulkan` 的 salvaged_code）。"
salvaged_code:
  - code/ext-mimo-mxfp4-vulkan/mimo.py
  - code/ext-mimo-mxfp4-vulkan/mimo.patch
  - code/ext-mimo-mxfp4-vulkan/mimo-layer2.patch
  - code/ext-mimo-mxfp4-vulkan/mimo_runner.patch
  - code/ext-mimo-mxfp4-vulkan/_MANIFEST-sha256.tsv
relations:
  - type: derived_from
    target: proj-ext-mimo-mxfp4-vulkan
    evidence: "本卡的实现口径全部出自该簇的 mimo.py / 两个补丁（同一批 mtime 2026-09-28~10-03 的文件）"
---

## ★ 原理（它为什么这么做）

**问题**：单卡显存装不下 MoE 的全部专家权重；而把每一层激活回读 CPU 会毁掉吞吐。
**做法**：把**逻辑激活保持在设备本地**，把专家权重做成**可按页请求的常驻银行**，让前向继续在 GPU 上跑；回读只发生在**需要比较的那一次**（`mimo.py:2-11`）。

**落地顺序（`master-plan.patch:11-24` 逐字）**：

```text
只读教师权重
  -> Layer0 分页执行
  -> Layer0 device-local hidden
  -> Layer1 attention tail
  -> Layer1 top-k 路由
  -> 8 专家 bounded resident bank
  -> 通用 384 专家 page lookup
  -> 70 层三变体执行器
  -> KV 分页与长上下文
  -> 能力/显存/速度评测
  -> DSH Desktop 独立 API
```

并逐字写明：**`runtime_ready=false` 在所有阶段保持，直到最后一阶段的证据全部闭合。**（`:25`）

## ★ 怎么实现（方法、命令、参数、阈值）

**唯一入口清单（`master-plan.patch:27-36` 逐字）**：

```text
C++：exact-runtime-prototype/vulkan_device_local_cross_dispatch_sync_probe.cpp
EXE：exact-runtime-prototype/vulkan_device_local_cross_dispatch_sync_probe.exe
Runner：tools/mimo_device_local_cross_dispatch_sync_probe.py
层表：mimo-layer-table.json
静态总门：tools/mimo_static_preflight.py
运行契约门：tools/audit_mimo_runtime_contract.py
```
> "旧版本、旧探针、旧报告只作为历史证据保留，不再作为执行入口。"（`:36`）

**`--layer-full` 门（`mimo.patch:10-41` 逐字要点）** —— 这是可复用的"有界层门"范式：

```text
1) --layer-full 后必须跟一个层号；解析必须消费完整参数；parsed 必须 <= 69
   （否则 "layer outside [0,69]"）
2) 该选项**只接受恰好一个**有界层（full_layer_ids.size() > 1 ⇒ 抛错）
3) 该层必须同时存在 attention payloads 与 router payload
4) 该层必须是 routed MoE 且 experts==384 且 top_k==8
   （否则 "requires a routed 384-expert layer"）
5) full_layer_id 必须 >= 2 且等于最后一个 SWA 层的 layer_idx
   （"bounded full-layer gate must close the final requested SWA layer"）
```

⇒ **每一层能力都配一个"自证形参合法"的入口门**：越界、重复、层类型不符、位置不符——**四类都在开跑前抛错**。

**三阶段探针与常量**（`mimo.py:37-71`）：`layer1_router_sync_only` → `…input_rms_qkv_append_swa_oproj_residual_postnorm_topk_route_t1` → `full_moe_global_page_state_plus_top8_moe_t1`；`HIDDEN=6144`、`ROPE_DIM=64`、`ROUTER_ROWS=384`、`RESIDENT_TOP8_COUNT=8`、`PAGE_REQUEST_WORDS=8`（请求 256 B）、页状态 `1=REQUESTED / 2=READY / 3=REJECTED`；启动阶段标记 `PIPELINES_/BUFFERS_/DESCRIPTORS_/STATIC_UPLOAD_/RESIDENT_BANK_UPLOAD_`；超时 30 s / 120 s。

**验证方法（可复用的两条）**：

1. **编译实物 + 反汇编对照**：每个探针留一个 `.obj`（如 `vulkan_mxfp4_paged_server.obj`、`vulkan_global_page_executor.obj`、`vulkan_layer0_persistent_executor.obj`），再用 `spirv-dis` 反汇编与 `tmp_spv_audit/*.dis` 对照 ⇒ **判断"内核编成了什么"**。
2. **命名契约 + 白名单**：产物名按 `mimo-artifact-naming-contract-v1.json` 解析，**legacy 别名不被接受为生产输出**（`mimo.py:10-11`）—— 防止旧名字的产物被当新结果。

## ★ 参考了什么（`references`）

- **原树位置**（从补丁头读出）：`D:\NexModels\research\mimo-v2.6\exact-runtime-prototype\`（`mimo.patch:1-5`）；计划原件 `…\docs\master-execution-plan-v1.md`（`master-plan.patch:2`）。
- **MiMo-V2.6 报告**（`tmp_mimo_report.txt`）：hybrid-SWA 架构、冻结 MoE router —— 这是"为什么按 SWA 层 + 路由层切"的上游依据。
- **HF/vLLM 上游**（`tmp_hf_*`、`tmp_vllm_model_executor_models_mimo_v2*.py`）。
- **未记录**：编译工具链版本、`mimo-layer-table.json` 与 `tools/*.py` 的正文 —— **参考来源未记录**。

## ★ 完成了什么（状态 + 可复算读数）

- **状态**：**有界探针 + 分层计划**，`runtime_ready=false` 由计划自己钉住（`master-plan.patch:25`）。
- **可复算读数（本卡实测）**：`C:\AI` 根有 **32 个 `vulkan_*.obj`（实测）**（最大 2,176,825 B）、`tmp_spv_audit/` **9 份 `.dis`**（最大 28,003 B）、`lookup.spv.txt` **23,617 B**、`VP_VULKANINFO_AMD_Radeon_RX_6800_XT_2_0_353.json` **356,800 B**（设备能力快照）；`mimo.patch` 25,656 B、`master-plan.patch`（133 行）。
- **★ 一处实测的断链**：`mimo.py` 依赖的 6 个同簇模块**全部不在盘上** —— `mimo_bf16_attention_semantic_probe.py`、`mimo_layer_spec_resolver.py`、`mimo_range_reader.py`、`mimo_expert_page_manager.py`、`mimo_static_preflight.py`、`mimo-artifact-naming-contract-v1.json`（本卡逐个 `Test-Path` = **MISSING**，`C:\` 根下也无）。且 `D:\NexModels` 全树**只剩 1 个文件**、`D:\NexModels\research\mimo-v2.6` **不存在** ⇒ **探针当前不可运行**；只能靠补丁与计划重建目录后重写缺失模块。
- **机制级读数**：**无读数**（未跑探针）。

## 坑与教训

1. **"补丁头"是最可靠的原树坐标**：`mimo.patch` 第一行就写明改的是 `D:\NexModels\research\mimo-v2.6\…`，比任何目录名都准 —— **盘点时先读补丁头，能定位到已消失的母树**。
2. **散落副本会假装成完整工程**：`C:\AI` 根有一整套 `.py/.cpp/.obj/.dis`，看着齐全，**实际缺 6 个必需模块且母树已不在** ⇒ 判 `not-ready`，不许当"实现了 MiMo 推理"。
3. **有界门要"四类越界都抛错"**：`--layer-full` 的 `<=69` / 唯一层 / MoE 类型 / 关闭末层，缺一条就会让"跑了但跑的是错的层"混过去。
4. **`.obj` + `.dis` 成对保留**：只有 `.obj` 无法判断编译结果，只有 `.dis` 无法复现输入。

## 待办 / 可清理项

- 未读：`mimo.cpp`(286 KB)、`tmp_spv_audit/*.dis` 正文、`master-plan.patch` 其余 93 行（"已关闭阶段"清单）。
- **不得删除** `.obj`/`.dis`/`.patch`/`.py`；它们是目前仅存的"这条线存在过"的证据。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述这张卡；该簇以 `proj-ext-mimo-mxfp4-vulkan` 卡为准（当前 `not-ready`）。