---
id: know-ext-mxfp4-fp8-quantization
title: MXFP4/FP8 量化口径——dtype 选择、amax 求法与 TP/EP 归约规则
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 从 tmp_quant_utils.py 实读的量化口径：FP8 取平台 dtype、FP4/MXFP 缩放用 uint8、INT4/INT8 用 uint4b8/uint8b128；amax 用 aminmax；分片权重的 amax 必须在 TP 组内 all_reduce(MAX)，MoE 权重在 EP 组内归约（EP 下 moe_tp_size=1 无需归约）。
tags: [量化, MXFP4, FP8, amax, vLLM, 张量并行, MoE]
source_paths:
  - C:/AI/tmp_quant_utils.py
  - C:/AI/tmp_mxfp4.py
  - C:/AI/tmp_oracle_mxfp4.py
  - C:/AI/tmp_spv_audit
confidence: medium
unread: false
references:
  - C:/AI/tmp_quant_utils.py:1-2  （SPDX-License-Identifier: Apache-2.0；SPDX-FileCopyrightText: Copyright contributors to the vLLM project）
  - C:/AI/tmp_quant_utils.py:3  （原文："This file is used for /tests and /benchmarks."）
  - C:/AI/tmp_mimo_report.txt  （MiMo-V2.6 报告：hybrid-SWA + MoE + 冻结 router，是这条量化/分页研究的上游模型背景）
  - C:/AI/tmp_spv_audit/f8_e4m3_gemm_bf16_packed_candidate.dis  （当时的 f8_e4m3 GEMM 反汇编基线，说明实测过 FP8 e4m3 与 bf16 的混合装包）
  - C:/AI/tmp_spv_audit/bf16_gemm_halftile.dis
  - C:/AI/tmp_spv_audit/f8_e4m3_qkv_packed_bf16_candidate.dis
extraction:
  read_level: partial
  files_read: 1
  notes: "读 tmp_quant_utils.py 前 70 行（dtype 常量 + 三个 amax 函数全文）；**未读** tmp_mxfp4.py(34,289 B)、tmp_oracle_mxfp4.py(75,421 B)、tmp_test_rocm_mxfp4.py、tmp_rocm.py、tmp_spv_audit/*.dis 正文 ⇒ 打包/解包与内核实现**未明**"
deletion_readiness: partial
what_would_be_lost: "若删掉这几个文件，会永久失去：(1) `tmp_oracle_mxfp4.py`(75,421 B) 与 `tmp_mxfp4.py`(34,289 B) —— **MXFP4 参考实现与打包/解包的唯一现场**（本卡未抢救、未读）；(2) `tmp_quant_utils.py`(35,333 B) 这个 vLLM 量化工具副本（**上游可取回**，但当时用的是哪个版本未记录）；(3) `tmp_spv_audit/` 9 份 `.dis` —— 当时的 SPIR-V 反汇编基线。"
relations:
  - type: evidence_for
    target: proj-ext-mimo-mxfp4-vulkan
    evidence: "C:/AI/tmp_quant_utils.py 与 tmp_spv_audit/*.dis 是该研究簇的量化与内核侧证据（同一批 mtime 2026-09-28~30 的文件）"
---

## ★ 原理（它为什么这么做）

**量化要说清三件事**：用什么 dtype 承载、scale 怎么算、以及在**并行切分**下 scale 怎么保持一致。

第三件最容易被忽略：权重被张量并行（TP）切成多片时，**每片单独求 amax 会得到各自不同的 scale**；要让每个分片"像在完整权重里一样"得到同一个 scale，就必须在 TP 组内做 `MAX` 归约。MoE 权重同理，但归约范围变成 **EP 组**（专家并行组）。

## ★ 怎么实现（方法、命令、参数、阈值）

**dtype 口径**（`tmp_quant_utils.py:21-25` 逐字）：

```python
FP8_DTYPE     = current_platform.fp8_dtype()   # 由平台决定（不是硬编码 e4m3/e5m2）
FP4_DTYPE     = torch.uint8                    # FP4 用 uint8 承载（一字节两值）
MXFP_SCALE_DTYPE = torch.uint8                 # MX 的 scale 也用 uint8 承载
INT4_DTYPE    = scalar_types.uint4b8           # 4bit、8 位 bias，对称
INT8_DTYPE    = scalar_types.uint8b128         # 8bit、128 bias
```

**amax 求法（避免物化全尺寸 abs）**（`:35-40` 逐字）：

```python
def weight_amax(weight, *, dim=None, keepdim=False):
    """``max(|weight|)``, without materializing a full-size ``abs()``."""
    lo, hi = weight.aminmax(dim=dim, keepdim=keepdim)
    return torch.maximum(lo.abs(), hi.abs())
```

**TP 分片下的 scale 一致性**（`:43-54` 逐字，含 docstring 的理由）：

```python
def amax_for_tp_weight_quant(amax, is_sharded):
    """Reduce a weight ``amax`` over the TP group when the weight is sharded
    along a dim the ``amax`` reduces over, so each shard derives the same scale
    it would as part of the whole weight."""
    if is_sharded:
        torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX,
                                     group=get_tp_group().device_group)
    return amax
```

**MoE 权重下的归约范围**（`:57-68` 逐字）：

```python
def amax_for_moe_weight_quant(amax, moe_tp_size):
    """... That sharding is flattened over DP x PCP x TP, exactly the EP group's
    span. Under EP ``moe_tp_size`` is 1 and each rank owns whole experts, so no
    reduction is needed."""
    if moe_tp_size > 1:
        torch.distributed.all_reduce(amax, op=torch.distributed.ReduceOp.MAX,
                                     group=get_ep_group().device_group)
    return amax
```

**判据**：① 分片权重上算出的 scale 必须与"整权重算一次"的结果**逐位一致**（这才是上面两个归约存在的理由）；② FP8 的 dtype **必须取自平台**（`current_platform.fp8_dtype()`），硬编码会在不支持 e5m2 的卡上静默出错。

## ★ 参考了什么（`references`）

- **vLLM**：`tmp_quant_utils.py:1-3` 的 SPDX 头逐字写着 *Apache-2.0 / Copyright contributors to the vLLM project*，以及 *"This file is used for /tests and /benchmarks."* ⇒ **这份量化工具口径的来源是 vLLM 的测试/基准工具**。
- **MiMo-V2.6 报告**（`tmp_mimo_report.txt`）：提供"为什么要在 MoE + 冻结 router 的模型上做低比特"的背景。
- **实测过的格式**（从 `tmp_spv_audit/` 文件名读出）：`f8_e4m3_gemm_bf16_packed_candidate`、`bf16_gemm_halftile`、`f8_e4m3_qkv_packed_bf16_candidate` ⇒ **当时在 Vulkan 侧试的是"FP8(e4m3) 权重/激活装包 + bf16 累加"的组合**。
- **未记录**：vLLM 副本的版本/commit；`tmp_mxfp4.py` 里 MXFP4 打包实现的参考出处 —— **参考来源未记录**。

## ★ 完成了什么（状态 + 可复算读数）

- **状态**：口径与工具已落地（`tmp_quant_utils.py` 966 行、`tmp_oracle_mxfp4.py` 75,421 B 参考实现），**但本卡未复跑任何量化**。
- **可复算读数（文件级，本卡实测）**：`tmp_quant_utils.py` 35,333 B；`tmp_mxfp4.py` 34,289 B；`tmp_oracle_mxfp4.py` 75,421 B；`tmp_rocm.py` 42,379 B；`tmp_test_rocm_mxfp4.py`（存在，体量未单列）；`tmp_spv_audit/` 9 份 `.dis`（最大 28,003 B）。
- **数值读数**：**无读数**（未跑量化误差/吞吐对比）。

## 到哪一步（事实层）

本卡的"事实层"就是上面几条文件级读数；**机制层只覆盖到 amax 与 dtype 口径**，**MXFP4 的打包/解包与内核实现未读**。

## 怎么重新做出来

1. 取 vLLM 的量化测试工具（本卡指向的副本是 `C:/AI/tmp_quant_utils.py`；上游 = vLLM 仓库，**版本未记录**）。
2. 对权重做 `weight_amax`；**分片权重必须先按 TP/EP 归约**（上面两个函数），再派生 scale。
3. 按 `FP8_DTYPE = current_platform.fp8_dtype()` 选类型，FP4/MXFP scale 用 `uint8` 承载。
4. 内核侧：用 `spirv-dis` 反汇编自己编出的模块，与 `tmp_spv_audit/*.dis` 对照（**这三份是当时的基线**）。
5. 判据：分片 scale 与整权重 scale 逐位一致；`.dis` 与基线在关键指令上一致。

## 关键代码（自足性要求）

上面的 `weight_amax` / `amax_for_tp_weight_quant` / `amax_for_moe_weight_quant` 三段**已逐字内联**；dtype 常量已内联。**未内联**：MXFP4 打包/解包与 GEMM 内核 —— 因为**本卡未读**，按 §8.7 记为「未读／未明」，不编。

## 坑与教训

1. **硬编码 FP8 类型会静默出错**：必须 `current_platform.fp8_dtype()`。
2. **分片 amax 不归约 = 每个分片一套 scale** ⇒ 反量化后拼接就错；这是并行下最隐蔽的量化 bug。
3. **MoE 的归约范围是 EP 组**，不是 TP 组；EP 下 `moe_tp_size=1` 时**不需要归约**（docstring 明写）。
4. **`.dis` 是"内核编成了什么"的唯一证据**：只留 `.obj` 无法判断编译结果。

## 待办 / 可清理项

- 要判 `ready` 必须先读 `tmp_oracle_mxfp4.py` 与 `tmp_mxfp4.py`（MXFP4 参考实现与打包口径）。
- `tmp_quant_utils.py` 若只作副本可清（**仅建议**：上游可取回，但**版本未记录**）。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述这张卡；相关簇能否删除以 `proj-ext-mimo-mxfp4-vulkan` 卡为准（当前 `not-ready`）。