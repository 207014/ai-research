---
id: proj-ext-mimo-mxfp4-vulkan
title: C:\AI 根目录的 MiMo-V2 研究与 Vulkan 持久化 MoE 执行器簇
type: project
status: active
created: 2026-11-02
updated: 2026-11-02
summary: C:\AI 根目录散落的一整条真实研究线：MiMo-V2.6 报告抓取件、HF 版 modeling_mimo_v2.py、自写探针 mimo.py/mimo.cpp 与 32 个 vulkan_*_probe.obj、MXFP4/FP8 量化脚本、SPIR-V 反汇编。母树 D:\NexModels\research\mimo-v2.6 已不在盘上，6 个依赖模块缺失 ⇒ 探针不可运行。
tags: [MiMo, Vulkan, MXFP4, MoE, 专家分页, 持久化执行器, material-only]
source_paths:
  - C:/AI/mimo.py
  - C:/AI/mimo.cpp
  - C:/AI/modeling_mimo_v2.py
  - C:/AI/tmp_quant_utils.py
  - C:/AI/tmp_mxfp4.py
  - C:/AI/tmp_oracle_mxfp4.py
  - C:/AI/mimo.patch
  - C:/AI/master-plan.patch
  - C:/AI/tmp_spv_audit
  - C:/AI/vulkan_device_local_cross_dispatch_sync_probe.obj
  - C:/AI/VP_VULKANINFO_AMD_Radeon_RX_6800_XT_2_0_353.json
  - C:/AI
confidence: medium
unread: false
material_only: true
references:
  - C:/AI/tmp_mimo_report.txt
  - C:/AI/tmp_mimo_report.pdf
  - https://huggingface.co/api/datasets/...  （tmp_hf_*.json / tmp_hf_README.md 是当时对 HF 上游的抓取件；具体 repo 名需按抓取件内容复核——本卡未逐条核对）
  - C:/AI/modeling_mimo_v2.py:1-16  （Apache-2.0，Copyright 2026 Xiaomi Corporation + HuggingFace Inc. team ⇒ 实现基于 HF transformers 的官方/移植版本）
  - C:/AI/mimo-artifact-naming-contract-v1.json  （mimo.py:34 引用的命名契约）
extraction:
  read_level: partial
  files_read: 6
  notes: "读 mimo.py 前 75 行、modeling_mimo_v2.py 前 55 行、tmp_quant_utils.py 前 70 行、tmp_mimo_report.txt 前 80 行、目录说明.txt 全文、_b1-prechange 的 adapter 头 20 行；**未读** mimo.cpp(286 KB)、60+ .obj（二进制）、tmp_*.html 正文、tmp_spv_audit 的 .dis 正文"
deletion_readiness: not-ready
what_would_be_lost: "若现在删掉簇内文件，会永久失去：(1) **自写探针与内核装配链** —— `mimo.py`(127,283 B)、`mimo.cpp`(286,035 B)、`modeling_mimo_v2.py`(85,516 B)、`mimo.patch`(25,656 B)/`mimo-layer2.patch`/`mimo_runner.patch`、`mimo_layer_spec_resolver`/`mimo_range_reader`/`mimo_expert_page_manager`/`mimo_static_preflight` 等同簇模块（**本卡只读了 mimo.py 的导入与常量，未抢救任何一个文件**）；(2) **32 个 `vulkan_*_probe.obj`**（单文件最大 2,176,825 B，`vulkan_device_local_cross_dispatch_sync_probe.obj`）—— 它们是**"某个探针当时能编译通过"的唯一实物**，虽然 .obj 可重编译，但**重现需要同一套源码与工具链**；(3) `tmp_spv_audit/` 的 9 份 SPIR-V 反汇编（`f8_e4m3_gemm_bf16_packed_candidate.dis` 等）—— **反汇编是当时编译产物的快照**；(4) `VP_VULKANINFO_AMD_Radeon_RX_6800_XT_2_0_353.json`(356,800 B) —— 当时的 Vulkan 设备能力快照。**注**：`tmp_mimo_report.*` 是外部论文抓取件（非自产），`tmp_*.html` 同理。"
salvaged_code:
  - code/ext-mimo-mxfp4-vulkan/mimo.py
  - code/ext-mimo-mxfp4-vulkan/modeling_mimo_v2.py
  - code/ext-mimo-mxfp4-vulkan/tmp_quant_utils.py
  - code/ext-mimo-mxfp4-vulkan/tmp_mxfp4.py
  - code/ext-mimo-mxfp4-vulkan/tmp_oracle_mxfp4.py
  - code/ext-mimo-mxfp4-vulkan/mimo.patch
  - code/ext-mimo-mxfp4-vulkan/mimo-layer2.patch
  - code/ext-mimo-mxfp4-vulkan/mimo_runner.patch
  - code/ext-mimo-mxfp4-vulkan/modify_mimo_layer2.py
  - code/ext-mimo-mxfp4-vulkan/lookup.spv.txt
  - code/ext-mimo-mxfp4-vulkan/_MANIFEST-sha256.tsv
  - code/ext-mimo-mxfp4-vulkan/_INVENTORY-cai-root-files.tsv
reproduce: |
  A. 拿到外部参照（第 4 面）
     1) MiMo-V2.6 技术报告：`tmp_mimo_report.txt`（135,399 B，纯文本）+ `tmp_mimo_report.pdf`（3,046,687 B，同内容的 PDF）—— 两者都已在盘上；**未记录原始 URL**（属"参考来源未记录"），若原文件丢失只可按标题 `MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement`（LLM-Core Xiaomi）重新检索。
     2) HF 上游：`tmp_hf_README.md`、`tmp_hf_config.json`、`tmp_hf_dflash_config.json`、`tmp_hf_model.safetensors.index.json`、`tmp_vllm_model_executor_models_mimo_v2*.py` 是当时对 HF/vLLM 上游的**抓取件**；恢复方式 = 按抓取到的 repo 名重新下载（**本卡未逐条核对 repo 名**）。
  B. 重建 Vulkan 侧（关键：读 `mimo.py` 的导入链，同簇模块都是它 import 的）
     1) 依赖模块（mimo.py:52-61 逐条 import）：`mimo_bf16_attention_semantic_probe.build_rotary_tables`、`mimo_layer_spec_resolver.{LAYER_TABLE,build_layer_dispatch_plan,load_layer_table,sha256_path}`、`mimo_range_reader.RangeReader`、`mimo_expert_page_manager.ExpertPageManager`、`mimo_static_preflight.run_preflight`。
     2) 编译：每个探针对应一个 `.obj`（如 `vulkan_mxfp4_paged_server.obj`、`vulkan_mimo_layer1_prefix_tail_router_selected_page_same_graph_probe.obj`）⇒ 用同一套 shader/宿主源码 + 当时工具链重编（**工具链版本未记录**，属未核实项）。
     3) 阶段名（mimo.py:37-39）：`layer1_router_sync_only` → `layer1_router_sync_plus_input_rms_qkv_append_swa_oproj_residual_postnorm_topk_route_t1` → `full_moe_global_page_state_plus_top8_moe_t1`；落地顺序即"先同步路由、再拼 SWA/oproj/residual、最后全 MoE 全局分页"。
     4) SPIR-V 审计：用 `spirv-dis` 对编译出的模块反汇编，与 `tmp_spv_audit/*.dis`（`f8_e4m3_gemm_bf16_packed_candidate.dis` / `bf16_gemm_halftile.dis` / `f8_e4m3_qkv_packed_bf16_candidate.dis`）对照 —— 这几份 .dis 就是**当时的反汇编基线**。
  C. 判据（探针跑通的标准，取自 mimo.py 头注释与常量）
     - 头部自述（mimo.py:2-11）：保持 `activation.layer0.final_hidden` **设备本地**，把有界探针表示 `layer0_final_hidden_f32` 绑定到**同一 Vulkan 设备与同一 primary command buffer** 中的 router descriptor set；**只在 router dispatch 之后才做回读**比较；**这是 T=1..4 传输探针，不是 70 层运行时，也不是能力声明**；**产物名按命名契约解析，legacy 别名不被接受为生产输出**。
     - 常量（mimo.py:64-71）：`HIDDEN=6144`、`ROPE_DIM=64`、`ROUTER_ROWS=384`、`RESIDENT_TOP8_COUNT=8`、`PAGE_REQUEST_WORDS=8`、`PAGE_REQUEST_BYTES=8*8*4=256`；页状态 `PAGE_REQUESTED=1 / PAGE_READY=2 / PAGE_REJECTED=3`。
     - 启动阶段标记（mimo.py:42-48）：`PIPELINES_`/`BUFFERS_`/`DESCRIPTORS_`/`STATIC_UPLOAD_`/`RESIDENT_BANK_UPLOAD_` —— **用它判断启动是否走到各阶段**；超时 `READY_TIMEOUT_SECONDS=30.0`、`JOB_RESULT_TIMEOUT_SECONDS=120.0`。
---

## 是什么

`C:\AI` 根目录（152 个文件）里有一整条**没有被任何卡覆盖**的真实研究线：**MiMo-V2 系列大模型的底层研究 + 在 AMD RX 6800 XT 上用 Vulkan 把 MoE 专家分页搬进常驻显存的探针簇**。它散落在根目录，没有目录外壳，因此两次盘点都漏掉了。

## ★ 原理（它为什么这么做 / 机制是什么）

**读到的部分**（`mimo.py:2-11` 头注释逐字要点）：

- 目标是把逻辑边 `activation.layer0.final_hidden` **保持在设备本地**（不每层回读 CPU），并把其有界探针表示 `layer0_final_hidden_f32` **绑定到同一 Vulkan 设备、同一 primary command buffer 里的 router descriptor set**；**回读只在 router dispatch 之后做一次**，用于比较。
- 定位明确写着：**"This is a T=1..4 transport probe, not a 70-layer runtime or a capability claim."** ⇒ 它是**传输/同步可行性探针**，不是完整推理运行时。
- 命名纪律：`Artifact names are resolved against the project naming contract; legacy aliases are not accepted as production outputs.`（引用 `mimo-artifact-naming-contract-v1.json`）。

**未读／未明的部分（显式声明）**：**MiMo 的 hybrid-SWA + MoE 路由为什么这么切层**、**专家分页为什么用 8 词请求粒度**、**为什么必须 same-graph（同图）** —— 这些从 `mimo.cpp`(286 KB) 与同簇模块才能读全，**本卡未读，故不解释**。

## ★ 怎么实现（方法、命令、参数、阈值）

**组网结构**（从 `mimo.py` 的导入与常量可复现的骨架）：

```python
# mimo.py:32-39, 64-71（逐字常量）
NAMING_CONTRACT = ROOT / "mimo-artifact-naming-contract-v1.json"
CANONICAL_HIDDEN_BUFFER = "layer0_final_hidden_f32"
CANONICAL_GATE = "device_local_cross_dispatch_sync"
ROUTER_SYNC_ONLY_STAGE = "layer1_router_sync_only"
SEMANTIC_SWA_T1_STAGE = "layer1_router_sync_plus_input_rms_qkv_append_swa_oproj_residual_postnorm_topk_route_t1"
SEMANTIC_FULL_MOE_T1_STAGE = "full_moe_global_page_state_plus_top8_moe_t1"

HIDDEN = 6144; ROPE_DIM = 64; ROUTER_ROWS = 384
RESIDENT_TOP8_COUNT = 8; PAGE_REQUEST_WORDS = 8
PAGE_REQUEST_BYTES = RESIDENT_TOP8_COUNT * PAGE_REQUEST_WORDS * 4     # = 256
PAGE_REQUESTED, PAGE_READY, PAGE_REJECTED = 1, 2, 3
```

**三个递进阶段**（先用 `layer1_router_sync_only` 证明"路由同步"这一步，再叠加 SWA/oproj/residual/postnorm/topk，最后到 `full_moe_global_page_state_plus_top8_moe_t1` 全 MoE 全局分页）⇒ **每阶段都有对应 `.obj` 作为编译实物**（`vulkan_layer1_router_*` / `vulkan_mimo_swa_attention_*` / `vulkan_mxfp4_paged_server.obj` …）。

**模块分工**（`mimo.py:52-61` 的 import 即接口）：`mimo_layer_spec_resolver`（`LAYER_TABLE` / `build_layer_dispatch_plan` / `sha256_path`）、`mimo_range_reader.RangeReader`（按区间读权重）、`mimo_expert_page_manager.ExpertPageManager`（专家页管理）、`mimo_static_preflight.run_preflight`（静态预检）、`mimo_bf16_attention_semantic_probe.build_rotary_tables`（旋转位置表）。

**启动可观测性**：用 `PIPELINES_` / `BUFFERS_` / `DESCRIPTORS_` / `STATIC_UPLOAD_` / `RESIDENT_BANK_UPLOAD_` 五个前缀标记启动阶段；`READY_TIMEOUT_SECONDS=30.0`、`JOB_RESULT_TIMEOUT_SECONDS=120.0`。

## ★ 参考了什么（`references`）

- **MiMo-V2.6 技术报告**：`tmp_mimo_report.txt`(135,399 B) / `tmp_mimo_report.pdf`(3,046,687 B) —— 标题逐字 `MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement`，作者 `LLM-Core Xiaomi`。报告要点（本卡实读前 80 行）：omni-modal 家族、**hybrid-SWA 架构**、异步训练每步 **1,568 样本 / 2.7–3.7B tokens**、上下文最长 **1M**、**冻结 MoE router**、多层 reward hacking 防御、groupwise agentic grading。(`:1-20`)
- **HF 上游抓取件**：`tmp_hf_README.md`、`tmp_hf_config.json`、`tmp_hf_dflash_config.json`、`tmp_hf_dflash_dflash.py`、`tmp_hf_model.safetensors.index.json`、`tmp_vllm_model_executor_models_mimo_v2{m,_mtp}.py`、`tmp_mimo_vllm_*` ⇒ **当时的参考对象是 HF/vLLM 侧的 MiMo-V2 实现**。
- **实现来源**：`modeling_mimo_v2.py:1-16` 的 license 头 = **Apache-2.0，Copyright 2026 Xiaomi Corporation + The HuggingFace Inc. team** ⇒ 这是**基于 HF transformers 的 MiMo-V2 实现（含 `configuration_mimo_v2` / Qwen2 基座）**，不是从零自写。
- **命名契约**：`mimo-artifact-naming-contract-v1.json`（被 `mimo.py:34` 引用；**本卡未读该文件内容**）。
- **未记录的部分**：`tmp_*.html` 的原始 URL、编译工具链版本 —— **参考来源未记录**。

## ★ 完成了什么（状态 + 可复算读数）

- **状态**：**探针簇，非生产运行时**（`mimo.py:8-9` 自述"T=1..4 transport probe, not a 70-layer runtime or a capability claim"）。
- **可复算读数（文件级，本卡实测）**：32 个 `vulkan_*_probe.obj` 中最大 `vulkan_device_local_cross_dispatch_sync_probe.obj` **2,176,825 B**（mtime 2026-10-01）；`vulkan_layer0_router_same_device_probe.obj` 1,019,590；`vulkan_mimo_layer1_prefix_tail_router_selected_page_same_graph_probe.obj` 917,693；`vulkan_mxfp4_paged_server.obj` 671,189；`vulkan_mxfp4_page_lookup_server.obj` 648,536；`mimo_f8_server_down_debug.obj` 738,527。`tmp_spv_audit/` 9 份反汇编（最大 `f8_e4m3_gemm_bf16_packed_candidate.dis` 28,003 B）。
- **机制级读数**：**本卡没有**（未跑探针，未读 cpp/日志）。⇒ 按 §8.7 显式记为「**无读数**」。

## 到哪一步（事实层）

| 文件 | 体量 | mtime |
|---|---|---|
| `mimo.cpp` | 286,035 B | 2026-10-01 |
| `mimo.py` | 127,283 B | 2026-10-01 |
| `modeling_mimo_v2.py` | 85,516 B | 2026-09-28 |
| `mimo.patch` | 25,656 B | 2026-10-01 |
| `tmp_oracle_mxfp4.py` | 75,421 B | 2026-09-28 |
| `tmp_quant_utils.py` | 35,333 B | 2026-09-28 |
| `tmp_mxfp4.py` | 34,289 B | 2026-09-28 |
| `tmp_rocm.py` | 42,379 B | 2026-09-28 |
| `lookup.spv.txt` | 23,617 B | 2026-09-30 |
| `VP_VULKANINFO_AMD_Radeon_RX_6800_XT_2_0_353.json` | 356,800 B | 2026-09-30 |
| `vulkan_*.obj` ×32（实测） | 最大 2,176,825 B | 2026-09-28 ~ 10-01 |

## 坑与教训

1. **没有目录外壳的真东西**：这条线全部散在 `C:\AI` 根，**两次盘点都漏了**（因为它既不是子目录、也没被 `C:/AI` 聚合卡点名）。⇒ **盘点必须包括"根目录散落文件"这一层**。
2. **`.obj` 不是垃圾**：32 个 `.obj` 是"某个探针当时能编译通过"的唯一实物；删掉后**重编译需要同一套源码与工具链**（工具链版本未记录）。
3. **删 `.obj` 前先看 `.dis`**：`tmp_spv_audit/*.dis` 是当时的 SPIR-V 反汇编基线 —— **它是判断"内核到底编成了什么"的唯一证据**。
4. **自述边界要照抄**：`mimo.py` 自己写着"不是 70 层运行时、不是能力声明"，引用时**不许升级成"实现了 MiMo 推理"**。

## 待办 / 可清理项

- `isd` 未读：`mimo.cpp`、同簇 `mimo_*.py` 模块、`tmp_spv_audit/*.dis` 正文、`mimo-artifact-naming-contract-v1.json`。
- **在读完 `mimo.cpp` 与同簇模块之前不得删除**；`.obj`/`.dis` 属"编译实物"，**不作缓存清理**。
- `vc140.pdb`(872,448 B) 是 MSVC 调试符号，**与 .obj 同源**，一并保留。

> **删除就绪度口径**：本簇能否删除以本卡为准（该簇唯一 project 卡），当前 **`not-ready`** —— 只读了探针头与常量，未抢救任何源文件。