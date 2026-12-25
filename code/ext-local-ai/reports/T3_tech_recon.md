# T3 全机技术侦察报告

> 任务：task-3 ｜ 执行者：scout ｜ 交付路径：C:\本地AI\reports\T3_tech_recon.md
> 性质：**只读静态侦察**。本报告未下载、未加载、未运行任何模型，未修改任何被扫描目录。
> 证据规则：每条发现标注**证据强度**——【原文】= 直接读到源码/文档原句（附 文件:行号）；【推断】= 由原文推导，未直接验证；【未实测】= 目录/文件存在但内容未逐行核实。
> 数字规则：所有数字原样抄自被扫描项目自己的记录，**不代表本轮实测**。

---

## 0. 一句话结论

机器上已经存在一套**规模远超预期**的 MiMo-V2.6-Pro 低资源运行时预研资产（D:\NexModels\research\mimo-v2.6，约 165 个工具脚本 + 120 余份审计文档 + 60 余个 Vulkan compute shader + 一批独立可执行 probe），
它把我们四个目标里最难的两个（**满血 262K 的 KV 分页**、**低内存的权重/专家分页**）已经在**设计层和局部数值层打通了**，卡点明确落在**接入真实 GPU buffer / ggml graph replay** 和 **SSD 带宽与 p95/p99 未测**。

同时 `D:\aimx\src\llama.cpp` **不是原版 llama.cpp**：它有本地未提交补丁，实现了 `nex.expert_storage_count` + `blk.N.ffn_expert_map`（**保留原始 256 路 router，物理只存更小的专家库**），并且已有 identity-map 实测证据表明该机制本身不改变函数（171.9 prompt tok/s / 82.0 decode tok/s，算术仍正确）。
**这是本机现成、可直接复用的低内存 MoE 机制**，且它的失败边界（合并专家 → 能力崩）也已经被实测钉死。

---

## 1. 扫描范围与方法

### 1.1 实际扫到的位置

| 根 | 内容 | 规模 |
|---|---|---|
| `D:\aimx`（**`C:\aimx` 是它的 junction，同一份数据**） | 本地 Nex-N2.5 工作 Agent：llama.cpp 源码/构建、launch 脚本、记忆网关、前缀预热、Nex 专家改装工具链、8 份设计文档 | 顶层 11 项 |
| `D:\NexModels\research\mimo-v2.6` | MiMo-V2.6-Pro 低资源运行时预研：pager、KV 分页、Vulkan probe、量化、因子化、门禁框架 | tools 下 **165 个 .py**；根目录 **330+ 文件**（含 120+ md/json 报告、60+ .comp/.spv、40+ .exe probe） |
| `C:\AI`（小梦2 / 新版小梦 / xiaomeng成品 / WorkBuddy / 千问工作 / 翻译器幻 / 技术分享 / 通用智能 / 飞脑研究 等） | 主体树、记忆治理、Vulkan/OpenCL GPU 加速实测、翻译器 C++ 工程 | 顶层 185 项 |
| `C:\c\AI`（longxia = OpenClaw 单体仓库；xiaomeng成品；小梦2） | 记忆插件族（memory-core / memory-lancedb / active-memory / memory-wiki）、context-engine、llama-cpp/sglang/vllm provider | 大型 TS 仓库 |
| `D:\通用智能` | 从零实现的异构通用智能体实验项目（51 模块 + 预登记/裁定文档） | 顶层 15 项 |
| `D:\ai\xiaomeng_brain` | llama.cpp 早期基准实验残留（bench/mmap/ngl/imatrix 日志） | 约 40 文件 |
| `D:\models`（gguf / llama.cpp 二进制） | 历史 llama.cpp CPU/Vulkan 包、qwen2.5-0.5b-q4_k_m | 3 项 |

### 1.2 关键环境事实修正（重要）

1. **`C:\aimx` 是 `D:\aimx` 的 junction 软链接**（实测 `LinkType=Junction Target=D:\aimx`）。两条路径是同一份数据，任何"两个项目"的判断都是错觉；扫描只需一份。
2. **`C:\本地AI` 是全新目录**，扫描时只有 `logs / nex35b / reports / tools / _diag` 与那个 21.96GB GGUF。
3. **`C:\AI` 顶层噪声极大**：`C:\AI\.pytest_cache` 下有大量 `.pytest-tmp-*` 目录（每个含上百个用例残留目录），这些不是技术资产，本报告不计入。
4. **`C:\AI` 顶层还堆着上一轮 MiMo 预研的中间产物**（`capture_hidden_*.log`、`vulkan_*_probe.obj`、`tmp_mimo_*`、`tmp_mxfp4*.py`、`lookup.spv.txt`、`tmp_spv_audit`）——是 D:\NexModels 工作的溢出，不是独立技术。

---

## 2. 目标 A：无损（lossless）——现有资产

### A1. 「恒等映射」专家库：已验证的零能力损失物理专家重映射 ★★★

- **位置**：`D:\aimx\src\llama.cpp\src\llama-model.cpp:1328-1331`、`src\llama-model.cpp:1362-1364`、`src\llama-arch.cpp:460,910`、`src\llama-hparams.h:75-76`、`src\llama-model.h:339`、`src\models\qwen35moe.cpp:56,99-100,112,130-131,522,704`
- **做什么**：新增 GGUF 元数据键 `nex.expert_storage_count` 与张量 `blk.%d.ffn_expert_map`（`LLM_TENSOR_FFN_EXPERT_MAP`，`GGML_OP_GET_ROWS`）。逻辑 router 宽度仍是原始 `expert_count`，物理只分配 `n_expert_storage` 个专家；每层用 `ffn_expert_map` 把逻辑 expert id 映射到物理槽位。

  ```cpp
  // llama-model.cpp:1328
  // Nex shared-router files keep the logical router width in
  // qwen35moe.expert_count and store a smaller physical expert bank.
  // Other architectures leave this key absent and keep the old behavior.
  ml.get_key("nex.expert_storage_count",    hparams.n_expert_storage, false);
  ```

  ```cpp
  // qwen35moe.cpp:56
  const int64_t n_expert_weights = hparams.n_expert_storage > 0 ? hparams.n_expert_storage : n_expert;
  ```

- **对我们的用途**：这是**唯一在本机拿到过"改结构但函数不变"证据**的机制。用它做专家页冷热分层（把长尾专家放 SSD / 合并同一物理槽）时，误差来源被隔离成"映射表"与"专家合并"两件事，可以分别验收。
- **集成成本**：**低**。补丁已在源码里，构建产物 `D:\aimx\build\llama-vulkan\bin\Release` 已可用；生成映射文件的工具也已存在（`D:\aimx\tools\nex_model_converter\make_identity_map.py`）。
- **证据强度**：【原文】源码 + 工具存在；实测数字来自 `D:\aimx\docs\nex-root-principles-report.md:46`（见下）。
- **注意**：**该 repo 的 git reflog 只有一条 clone 记录**（`clone: from https://github.com/ggml-org/llama.cpp`，commit `2b129ccf`），说明这些改动**从未提交**，只存在于工作树。相关文件 mtime 为 2026-09-27 18:03–19:03（vs 基线 11:53），`src\models\mimo2.cpp` 为 2026-09-28 02:24。【原文+文件时间戳】
  → **风险**：任何 `git checkout/reset` 会静默丢掉这套能力。**接手第一件事应该是把这几处补丁导出成 .patch**。

### A2. 已实测的"无损"边界（哪些能无损、哪些不能）

`D:\aimx\docs\nex-root-principles-report.md`：

| 行 | 原文 | 含义 |
|---|---|---|
| :46 | "这个文件保留原始专家字节，只增加 blk.N.ffn_expert_map.weight 和 nex.expert_storage_count=256。自定义 Vulkan llama.cpp 加载后，原始算术提示仍输出 2，实测约 **171.9 prompt tok/s、82.0 decode tok/s**。说明 256 逻辑路由 → 物理专家库 的运行时映射没有改变原函数。" | 恒等映射 = 无损（同一硬件同一量化） |
| :30-36 | "`E((W1 + W2)/2, x) = (E(W1,x) + E(W2,x))/2` 一般不成立……把 256 个专家无损融成一个固定专家，只有在它们在所有可能 hidden 上几乎相同等特殊条件下才成立。" | 逐元素平均专家 = **不可能无损** |
| :26 | "专家编号可以整体置换，函数不变；每个 SwiGLU 的中间通道也可以同步置换：G/U 的行和 D 的列一起换，函数仍然相同。**因此权重坐标和权重欧氏距离都不能直接当作功能距离。**" | 分组必须先做置换对齐 |
| :48-54 | "E64 shared-router + medoid + Q4：约 5.6 GiB，能加载，约 87 tok/s，**但算术输出错误**。E128 router-probe + medoid + Q4……**仍不能可靠回答算术**。E128 使用真实 hidden 聚类后……**仍未通过算术门禁**。结论：保留原 router 只能消除路由器被重写的误差，**不能恢复被合并专家的非线性函数**。" | 三次失败实测 |
| :67 | "由于当前校准集只有 694 token，而 E128 每个物理组在 top-8 中平均只被激活约 7.7 次，拟合问题严重欠定；报告中的组内相对 MSE 最高达到**数千**，因此该文件只保留作失败对照，不能量化、不能接 DSH。" | `fit_group_down.py` 被明确拒绝 |

`D:\aimx\docs\extreme-local-deployment-plan.md:13,17`：

- "当前 APEX GGUF 已经不是普通 FP16 文件……继续对这个已经量化的文件做二次量化，只能作为实验副本，**不能当成无损转换**。"
- "换进制就突破熵下界 / 任意 400B 都能无损变成几十 GB / 把 400B 的复杂度全部折叠成一个短种子 —— 这些**不能直接当作工程承诺**。"

**结论（目标 A）**：本机已有的、可称为"无损"的只有 **A1 恒等映射**。任何专家合并/量化/低秩都必须挂在"候选 + 逐层门禁 + fail-closed 回退"框架下，而那个框架已经存在（见 E3）。

### A3. 有希望的"近无损"候选：gate-only 共享基（有独立 holdout 数字）

- **位置**：`D:\NexModels\research\mimo-v2.6\activation-operator-prototype-gate\gate_report.md`、工具 `tools\mimo_gate_only_operator.py`（422 行）
- **做法**：`gate_e(x) ≈ [1, (x - mu) P] C_e`，**只近似 gate_proj**；router / correction bias / top-8 / up_proj / down_proj 全部保持原样，未观测专家一律回退原始 MXFP4 页。
- **实测（原报告 L34-49）**：

  | layer | split | mean rel L2 | p95 rel L2 | max rel L2 | mean cosine | min cosine |
  |---|---|---:|---:|---:|---:|---:|
  | 1 | independent holdout | 0.0157922 | 0.0435654 | 0.142274 | 0.99984 | 0.996002 |
  | 2 | independent holdout | 0.0165155 | 0.0400971 | 0.115487 | 0.999975 | 0.997941 |

  route probe：top-k mismatch **0**，unchanged=`True`；activation basis rank 16，explained variance **0.997324 / 0.997875**；存储：operator 压缩后 **4,169,635 B**。
- **对我们的用途**：这是"**在保留原 router 与其余两个投影精确的前提下**，把一个投影换成 16 维激活基"的最保守方案，且有独立 holdout。可作为"部分无损压缩"的第一块试验田（不是全模型压缩）。
- **集成成本**：**高**。要新增 Vulkan kernel 承载 `[1,(x-mu)P]C_e` 算子 + 每专家回退页寻址；且当前只在 layer 1/2、512 行、无 logits/无 PPL 验证。
- **证据强度**：【原文】+【未实测端到端】。报告自身 L60-63 声明："no logits, perplexity, generation or end-to-end score was measured"、"A zero error can be caused by exact fallback. It does not prove that the shared basis generalizes."、"`runtime_ready=false`"。

### A4. 函数级专家聚类的真实结构（避免盲目压缩）

- **位置**：`D:\NexModels\research\mimo-v2.6\functional-grouping-results-layer1-2.md` + `functional-groups-layer1-2-v2.json`（152KB）
- **数字（原报告 L20-31）**：layer 1：24 组 → 签名 MSE 2.88e-4；48 组 → 2.31e-4；96 组 → 1.44e-4；192 组 → 6.35e-5；384 组 → 0。**最小组大小 1**（L37："最小组大小出现 1，说明不能把所有专家均匀地压成固定大小；稀有专家必须有独立页或单独残差预算。"）
- **对我们的用途**：给出"哪些层能压、压到什么程度、长尾必须留原页"的**实测依据**，而不是拍脑袋定统一压缩比。
- **集成成本**：低（读现成 JSON）。
- **证据强度**：【原文】。注意报告 L18 明确："这里的 MSE 是**函数签名聚类误差**，不是最终模型 logits 误差，也不是可以直接合并专家的证明。"

### A5. B0LM 的 int4 量化工具（能省存储，**不能省运行时显存**）

- **位置**：`C:\AI\xiaomeng成品\实现\int4_quant.py`（据 `D:\NexModels\research\mimo-v2.6\docs\low-memory-tool-map-v1.md:70-77`）
- **做什么**：128 参数一组打包 uint8 int4 + fp16 scale，按对象身份去重 tied weight；`dequantize_state_dict_int4()` 还原 fp16 state_dict。
- **判断（原文 L75）**："当前 B0LM load 路径**先完整反量化到 fp16**，主要节省磁盘/包体，**不保证运行时显存下降**"；且有精度护栏"ppl/考试掉点 ≤2pp 才接受"。
- **对我们的用途**：**不要**把它当成 GGUF 二次量化工具。`D:\aimx\docs\xiaomeng-optimization-integration.md:7` 已明确："二次打包会破坏 GGUF 的量化布局和 MoE 张量映射，所以没有套用。"
- **证据强度**：【原文】。
- **集成成本**：不适用（判断为不可直接用）。

---

## 3. 目标 B：满血 262K —— 现有资产

> 这块是本机资产最厚的部分。核心文档：`D:\NexModels\research\mimo-v2.6\kv-paging-audit.md`（291 行，26KB）。

### B1. 262K KV 容量账本（已闭合，可直接用于本机规划）★★★

- **位置**：`D:\NexModels\research\mimo-v2.6\kv-paging-audit.md:54-70`
- **数字（原文表格）**：

  | KV cache type | bytes/token/layer | GA 10 层 @262K | SWA 60 层 @256 physical cells |
  |---|---:|---:|---:|
  | F16/BF16 | 5,120 | 12.50 GiB | 75.0 MiB |
  | Q8_0（34 B/32） | 2,720 | 6.64 GiB | 39.84 MiB |
  | Q4_0/IQ4_NL（18 B/32） | 1,440 | 3.52 GiB | 21.09 MiB |

  公式 `(8×192 + 8×128)×2 = 5120 B`（L9-11 特意纠正了早先"多乘一次 2"的算术错误）。
- **对我们的用途**：
  - 直接回答"262K 到底要多少 KV"；
  - 原文 L70："262K BF16/F16 总 KV 约 `12.5 GiB + 75 MiB = 12.57 GiB`。1M 时 GA 变为 `50.0 GiB`……**1M GA cache 超出 31 GiB 主机 RAM，必须有 SSD/远程容量层或改用有损 KV 量化**。"
  - L187 补充："SWA `size_swa` 采用 `GGML_PAD(...,256)`，不是精确 128……实际 backend buffer 通常 ≥75 MiB（还随 `n_ubatch` 增长）。"→ **预算若按 37.5MiB 会低估**。
- **集成成本**：**低**（纯规划与门禁，改的是配置与验收表，不是代码）。
- **证据强度**：【原文】+ 源码引用（`llama-hparams.cpp:156-165`、`llama-kv-cache.cpp:209-244`、`llama-kv-cache-iswa.cpp:69-80`）。

### B2. KV 页存储原语（可 round-trip，含 CRC/原子提交）★★

- **位置**：`D:\NexModels\research\mimo-v2.6\tools\kv_page_store.py`（388 行）
- **做什么**（原文 `kv-paging-audit.md:204-210`）：仅依赖 Python 标准库；固定 `MIMOKVP1` framing，4 KiB 对齐 header，保存 model tag / layer / sequence / GA-SWA kind / RoPE variant / token range / K/V row bytes / payload bytes / CRC32；`write_page_bytes()` 用临时文件 + `fsync` + `os.replace` 原子提交；`read_page_header()` 只读 header；`read_page_bytes()` 返回前做 identity/geometry/截断/CRC 校验；`KVPageStore.read_range()` 排序并拒绝 overlap/gap。
- **验证**：`tools\mimo_kv_page_store_probe.py` → `kv-page-store-probe.json`：`atomic_commit_gate=true`、`header_and_range_restore_gate=true`、`negative_case_gate=true`，**`runtime_ready=false`**。
- **对我们的用途**：如果我们要自己搭"KV 落盘 + 按页恢复"，这是唯一现成的、带负例测试的页格式实现；页头字段设计（尤其 **RoPE variant**）是踩过坑的成果。
- **集成成本**：**中**。要接真实 backend buffer（stride/endianness）、GPU upload、graph replay。
- **证据强度**：【原文】+ 工具存在（行数实测）。

### B3. KV 运行时 executor + page-fault/replay 契约（状态机已定义）★★

- **位置**：`tools\kv_runtime_executor.py`（247 行）、`tools\kv_page_fault_contract.py`（158 行）、`tools\mimo_kv_runtime_probe.py`（248 行）、`tools\mimo_page_fault_contract_probe.py`（75 行）
- **状态机（原文 `kv-paging-audit.md:246-249`）**：

  ```text
  REQUESTED → READING → RESTORED → UPLOADING → READY
                                           ↘ REPLAY → COMMITTED
  read/upload/replay error → ROLLBACK
  ```

- **真实权重验证结果（原文 L239-241）**：
  - global layer 0：`max_abs=0.0`、`mean_abs=0.0`、`page_hits=10`、`page_misses=56`、`page_reads=56`、`payload_bytes_read=2,293,760`
  - SWA layer 1：同样 `max_abs=0.0`、`mean_abs=0.0`
  - `global_prefill_decode_page_gate=true`、`swa_prefill_decode_page_gate=true`、`page_fault_restore_gate=true`；`long_context_gate=false`、`full_transformer_gate=false`、`runtime_ready=false`
- **对我们的用途**：**这是"KV 分页在数值上正确"的最强证据**（零误差，真实 QKV，真实 RoPE）。缺的只有 GPU 侧。
- **集成成本**：**中**（Python 侧可直接跑；接 llama.cpp 需要 C++ 侧实现同样的 seam）。
- **证据强度**：【原文】。

### B4. 长上下文 bounded KV smoke（4K 实测，页协议可行）★★

- **位置**：`D:\NexModels\research\mimo-v2.6\docs\long-context-bounded-kv-v1.md`；脚本 `tools\mimo_long_context_bounded_smoke.py`（404 行）
- **命令（原文 L13-20）**：

  ```powershell
  python tools/mimo_long_context_bounded_smoke.py ^
    D:\NexModels\source\mimo-v2.6-pro ^
    --tokens 4096 --page-tokens 256 ^
    --samples 0,127,128,1023,4095 ^
    --output reports\mimo-long-context-bounded-smoke-v4.json
  ```

  （原文用的是 PowerShell 反引号续行；这里改用 ^ 以便排版）
- **结果（原文 L32-41）**：

  | Path | Range tested | Max abs diff | Page reads | Gate |
  |---|---:|---:|---:|---|
  | Layer 0 global | 0..position 五个采样点到 4096 | 5.36e-7 | 46 | pass |
  | Layer 1 SWA | max(0, position-127)..position | 4.77e-7 | 10 | pass |

  脚本硬上限 32768 token；报告记录 `teacher_weights_loaded=false`、`full_sequence_resident=false`、`gpu_allocated=false`、`runtime_ready=false`，262K flag 显式为 false；v4 run 耗时 **0.52 s**，host RSS **246,648,832 B**。
- **online softmax 的关键结论（原文 L74-79）**："At long context, global layers dominate storage. A bounded GPU resident budget must keep the 60 SWA rings resident and page global K/V through a small number of reusable device slots. **The online softmax state for one global query is small（`128` maxima + `128` denominators + `128*128` value accumulators in FP32, 66,560 bytes from `global-attention-page-abi-v1.json`）**, so global pages can be consumed sequentially without materializing the full attention matrix."
- **对我们的用途**：**这是"满血 262K"最关键的设计结论**——global attention 不需要一次性物化完整 KV，online softmax 状态只有 **66,560 B/query**，页可以顺序消费。方案 = SWA ring 常驻 + GA 历史流式分页。
- **集成成本**：**中**（算法已证；要的是 GPU 侧实现同协议）。
- **证据强度**：【原文】。

### B5. 真实 payload I/O 与多序列隔离门禁（有实测延迟）★

- **位置**：`tools\mimo_kv_storage_gate.py`（188 行）→ `kv-storage-gate.json`；原文 `kv-paging-audit.md:266-269`
- **实测数字（原文 L266）**："16 tokens、8-token page、2 rounds、每页 **40,960 B**；global p50/p95 restore latency 为 **0.1811/0.3698 ms**，观测吞吐约 **187 MiB/s**；SWA 为 **0.1530/0.1537 ms**，约 **272 MiB/s**。结果受 Windows 文件系统、OS page cache 和小页大小影响，**只是 host observation，不能当作 SSD sustained bandwidth**。"
- **多序列隔离**：`multi_sequence_isolation_gate=true`（seq 10/11 路径 disjoint，交叉读取被 identity 校验拒绝）。
- **结论（原文 L269）**：`ssd_bandwidth_gate=false`、`pcie_upload_gate=false`、`long_context_gate=false`、`runtime_ready=false`。
- **对我们的用途**：**I/O 下界的第一手数字**，但**必须重测**（冷 OS cache、1–8 MiB 合并读、p95/p99）。
- **集成成本**：低（可直接重跑同一脚本）。
- **证据强度**：【原文】。

### B6. 262K gate 清单（fail-closed，可直接当验收表）★★★

- **位置**：`kv-paging-audit.md:131-142`
- **内容**：6 项只读 probe（Metadata/layout、Synthetic page round-trip、Exact restore、Ring overwrite、Cold-read accounting、262K sparse position），每项都规定必须落地的指标：
  `kv_type_k/v`、`row_bytes_k/v`、`page_tokens`、`page_count`、`logical_bytes`、`physical_bytes`、`ssd_read_bytes`、`read_ranges`、`host_to_gpu_bytes`、`hit_ratio`、`max_abs`、`relative_l2`、`finite`、`p95/p99 latency`。
  "任何页校验、RoPE variant、ring mask、带宽或 full-transformer 项缺失，都保持 `runtime_ready=false`。"
- **对我们的用途**：**直接抄成我们的 262K 验收门禁**，不用重新设计指标。
- **集成成本**：**低**（文档级复用）。
- **证据强度**：【原文】。

### B7. 页语义的三条硬约束（踩过的坑）★★★

原文 `kv-paging-audit.md:74-77`：

1. **K 已是旋转后的值**。"`llama-graph.cpp:3131-3168` 根据 `hparams.is_swa(il)` 选择 base 或 SWA `k_rot`，先对 `q_cur/k_cur` 应用旋转，再执行 `cpy_k`……落盘页应记录 `rope_variant`（GA 10M 或 SWA 10K）、`rope_dim=64`、position start/end 和 config hash，**避免 restore 时误用另一套 cos/sin**。V 不做 RoPE。"
2. **SWA window 是 mask 语义，不是可截断 GA**。"SWA 的 sink bias 是每个 query head 的额外 softmax logit，**不是 KV token，不应落入 page payload**。"
3. **页必须保存 row stride/type**。"对于量化类型，页 header 记录 `row_bytes_k=row_size(type,1536)`、`row_bytes_v=row_size(type,1024)`；**不允许按 scalar bit 数猜长度**。"

补充（L198）："`mimo2.cpp:158-167` 对 Qcur/Kcur 先执行 `ggml_rope_ext`……`llama-graph.cpp:3165-3174` 再将已旋转的 K/V 写入当前 base 或 SWA cache。**因此页契约必须把已旋转 K 的位置和 GA/SWA RoPE variant 一起保存**；这不是在 restore 阶段随意重新套一张统一 RoPE 表即可替代的布局。"

- **对我们的用途**：如果我们自己做 KV 分页，**这三条不遵守就会静默产生数值错误而不是立刻 OOM**（原文 L186）。这是最值钱的"别重复踩坑"条目之一。
- **证据强度**：【原文】。

### B8. 纯 LRU 对顺序扫描无效（设计瓶颈，已定性）

- **位置**：`kv-paging-audit.md:100-109, 185`
- **原文**："单 token 的 GA attention 需要该层的完整历史。**纯 LRU 会在逐 token 生成时形成全历史扫描，必须使用 scan-aware policy**"；"先合并连续 page ranges，再发 1–8 MiB aligned SSD reads；双缓冲：GPU 计算 page `i` 时，host/SSD 预取 `i+1…i+p`"；"LRU key 包含 `model_hash/seq/layer/page/rope_variant/dtype`，**不能只用 page id**"。
- **SSD 读下界（L116-123）**：`page_bytes/layer = 256×5120 ≈ 1.25 MiB`；262K 全历史冷读 = **12.5 GiB/token**；1M = **50 GiB/token**。
- **对我们的用途**：**否决"加个 LRU 就完事"的直觉**；262K 只有在 host warm 常驻 12.5 GiB 时 SSD 稳态读才接近 0。
- **证据强度**：【原文】（算术 + 设计判断）。

---

## 4. 目标 C：低内存 —— 现有资产

### C1. Nex 专家映射（见 A1）+ 物理专家库 → 本机唯一已验证的低内存 MoE 手段 ★★★

`D:\aimx\docs\nex-n25-pro-localization-plan.md:61-75`（阶段三，**不改能力的内存方案**）：

```text
官方 Q4/Q5/Q6
+ mmap
+ GPU 常驻共享层
+ 热专家缓存
+ RAM 预取
+ 冷专家 SSD 保存
+ q4 KV cache + Flash Attention
```

原文补充："该阶段的目标是得到能力最高、显存较低的本地基线。**SSD 解决容量，不能替代显存带宽；GPU-first 是默认策略**，不能为了省显存无脑把所有专家放 CPU。"

`D:\aimx\docs\extreme-local-deployment-plan.md:132-142`（`--n-cpu-moe` 静态估算表）：

| 前 N 层专家放 CPU | CPU/RAM 权重 | GPU 权重 |
|---:|---:|---:|
| 4 | 约 1.30GiB | 约 9.66GiB |
| 8 | 约 2.35GiB | 约 8.61GiB |
| 12 | 约 3.22GiB | 约 7.74GiB |
| 16 | 约 4.00GiB | 约 6.96GiB |
| 40 / `--cpu-moe` | 约 9.56GiB | 约 1.40GiB |

**证据强度**：【原文】（静态估算，非驱动实测——原文 L132 自述"静态估算"）。

### C2. 本机三档实测（同一 GGUF，未改权重）★★★

`D:\aimx\docs\xiaomeng-optimization-integration.md:11-23`（测试硬件：RX 6800 XT 16GB、32GB DDR4、i5-13600K、Vulkan0）：

| 档位 | llama.cpp 关键参数 | 专用显存 | 主存工作集 | 小请求 decode |
|---|---|---:|---:|---:|
| 全 GPU | `-ngl 99 -fa on -ctk q4_0 -ctv q4_0` | 约 11.03GB | 约 1.5GB | 约 83 token/s（短样本） |
| CPU 专家 + SSD | `--cpu-moe --load-mode mmap --lazy-mode on` | 约 1.23–1.37GB | 约 2.0GB | 约 20.8 token/s（短样本） |
| CPU 专家 + RAM | `--cpu-moe --load-mode none --lazy-mode off` | 约 1.41GB | 约 10.1GB | 约 24.0 token/s（短样本） |

原文 L21："三档使用的是同一个 `Nex-N2.5-mini-APEX-I-Nano.gguf`，**没有修改权重**。"

- **对我们的用途**：**现成的显存-速度权衡表**（11.03GB ↔ 83 tok/s 与 1.37GB ↔ 20.8 tok/s）。注意这是 Nex-N2.5-mini，**不是我们手上的 27B**，只能当方法学参考。
- **集成成本**：低（照抄参数）。
- **证据强度**：【原文】+【推断】（换模型后数字不可外推）。

### C3. 现成启动壳：`start-nex-mixed.ps1`（参数纪律 + KV/cache 组合）★★

- **位置**：`D:\aimx\scripts\start-nex-mixed.ps1`
- **实际参数（实测 grep 该文件行号）**：
  - `:7 [int]$Context = 262144`（**默认就是 262144**）
  - `:8 [ValidateSet('mmap','ram')][string]$StorageMode = 'ram'`
  - `:11 [int]$CpuMoeLayers = 20`
  - `:20 [int]$CacheRam = 8192`
  - `:21 [switch]$NoKvOffload`；`:24 [switch]$PrefixWarmup`
  - `:35-36` `$loadMode = ram→'none' / mmap`；`$lazyMode = ram→'off' / on`
  - `:40-62` `--device Vulkan0 --load-mode $loadMode --lazy-mode $lazyMode --host 127.0.0.1 --port 8083 --api-key local -c $Context ... -fa on -ctk q4_0 -ctv q4_0 ... --fit off --cache-prompt --cache-reuse 256 --cache-ram $CacheRam --kv-unified --cache-idle-slots --alias nex-n2.5-mini --jinja --reasoning auto`
  - `:67-74` `--no-kv-offload` / `--cpu-moe` / `--n-cpu-moe N`
- **对我们的用途**：一份**已经把 KV 量化、prompt cache、cache-reuse、unified KV、fit off 全部配好**的参考命令行。`-ctk q4_0 -ctv q4_0` + `-fa on` 是低内存档的既定组合。
- **集成成本**：**低**。
- **证据强度**：【原文】（脚本行号已核对）。注意：`D:\aimx\runtime\launch-nex-*.cmd` / `.log` 全部为 **0 行空文件**（实测），所以**这些档位没有留下启动日志**。

### C4. MiMo pager 组件复用审计（接口映射表，可省一次设计）★★★

- **位置**：`D:\NexModels\research\mimo-v2.6\docs\pager-component-reuse-v1.md`（78 行）
- **可直接复用的三件套（原文 L7）**："Layer0 权重分页的最短路径是复用 `exact_runtime.py` 的 **SourceCatalog、PagePlanner 和 DoubleBufferedPager**。应使用通用 `TensorRef/pages_for_range` 规划 qkv、o_proj、dense FFN 的 F8/BF16 tensor；**不要调用只验证 MXFP4 expert 的 request**。"
- **接口映射表（原文 L18-38，节选）**：

  | 组件 | 行号 | 作用 | 结论 |
  |---|---|---|---|
  | `exact_runtime.py:134-227` SourceCatalog/TensorRef | 解析 safetensors index/header、dtype/shape/offset | **直接使用** |
  | `exact_runtime.py:297-337` PagePlanner.pages_for_range | 生成 payload-relative 页；默认 64 MiB、4 KiB 对齐 | **直接使用** |
  | `exact_runtime.py:416-457` DoubleBufferedPager | 两 bytearray slot 执行 source read | **直接使用**（单 worker、顺序等待、无 cache/eviction/CRC/GPU fence） |
  | `tools/mimo_range_reader.py:21-186` RangeReader | 精确 tensor-relative slice，不映射整 shard | 可作后端 |
  | `tools/mimo_virtual_page_index.py:53-212` | metadata-only | 仅作 catalog 输入（payload hash 为空，ready/runtime_ready=false） |
  | `tools/mimo_page_scheduler.py:64-127,171-252` | 流量/LRU 模拟 | Layer0 不需要；**page_keys 按绝对 start/page_size，而 virtual index 按 payload-relative，不能静默混用** |
  | `vulkan_global_page_executor.cpp:239-370` | device-local + host-visible staging + barrier；PAGEG/PAGEGF + online softmax 状态机 | 仅复用传输模式 |

- **推荐窄腰接口（原文 L60-64）**：

  ```text
  catalog(name) -> TensorRef
  plan(ranges, page_size) -> PagePlan
  stream(plan) -> Iterator[PageLease]
  release(lease)
  stats() -> PagerStats
  ```

- **最短落地顺序（原文 L72-76）**：5 步，从 SourcePager 包 Layer0 qkv/o_proj/dense-FFN 固定 ranges 开始；新增 UploadAdapter 只负责 pinned host/device-local copy、event/fence/barrier。
- **对我们的用途**：**这是一份现成的权重分页架构设计 + 组件映射 + 落地顺序**，直接可用，**别重造**。
- **集成成本**：**中**（要写 C++/Vulkan 侧 adapter；Python 侧可跑）。
- **证据强度**：【原文】。

### C5. 权重分页的静态收益（分配账本，非实测）

- **位置**：`D:\NexModels\research\mimo-v2.6\docs\ffn-paged-wiring-v1.md:36-40`
- **原文**：
  - "旧路径：gate/up/down 各自完整 device + host 两份，约 **576 MiB** 的 FFN 权重副本在 READY 前常驻。"
  - "分页路径：每个投影只保留一页 device + 一页 host；三投影合计约 **7 MiB**，另外有小的 FP32 tile 输出槽。"
  - "**该数字是分配账本，不是显存驱动实测**；实测必须等 canonical 新 exe 编译后做受护 T=1 运行。"
- **页 ABI（原文 L29-32）**：gate/up `M=128,K=6144` → 权重页 786,432 B + scale 192 B + 输出 512 B；down `M=128,K=16384` → 2,097,152 B + 512 B + 512 B。
- **对我们的用途**：说明"权重分页能把常驻从 576MiB 压到约 7MiB（单层单投影）"的**量级**，但**不是实测**，引用时必须原样标注。
- **证据强度**：【原文】（原文自述为分配账本）。

### C6. 专家页流量模拟（有真实 router 输入）★★

- **位置**：`D:\NexModels\research\mimo-v2.6\page-scheduler-report.md`（70 行）；工具 `tools\mimo_page_scheduler.py`（335 行）
- **配置（原文 L9-15）**：hidden 来自 `calibration-layer1-2-v2.npz`；模拟 GPU cache 8 GiB / RAM cache 24 GiB；虚拟页 64 MiB；router = sigmoid + `noaux_tc`，384 experts，top-8。
- **数字（原文 L23-36 节选）**：

  | layer | batch | exact tensor MiB/token | conservative page GiB/token | GPU page hit |
  |---:|---:|---:|---:|---:|
  | 1 | 1 | 153.00 | 0.5000 | 99.8% |
  | 1 | 8 | 22.76 | 0.0744 | 98.5% |
  | 1 | 64 | 4.22 | 0.0138 | 92.2% |
  | 2 | 1 | 153.00 | 0.6663 | 99.6% |

  Router-targeted stress（覆盖全部 384 专家的最坏情况，L40-47）：batch 64 时 GPU page hit 掉到 **64.4% / 53.2%**。
- **结论（原文 L51-56）**："Larger microbatches reduce unique experts per row and amortize reads, but a large first batch increases working-set latency. A scheduler should choose a batch window from the current route entropy and stop waiting when the window would delay the first token."；"Exact paging alone reduces resident VRAM; it does not make SSD traffic disappear. A fused GPU decode/GEMM path is required to keep CPU use low."
- **安全声明（L66-69）**："Source model remains read-only. No expert payload was decoded by this probe. No candidate weights were written. `runtime_ready=false` and no DSH connection was attempted."
- **对我们的用途**：给"batch 窗口 ↔ 专家页流量 ↔ 命中率"的定量关系；也给出了最坏情况（全覆盖路由）的命中率地板。
- **证据强度**：【原文】；原文 L60 明确"These numbers are not cold SSD throughput, TTFT, TPOT, or a quality result."

### C7. 专家 payload host LRU 缓存 ★

- **位置**：`tools\mimo_expert_payload_cache.py`（176 行）+ `mimo_expert_payload_cache_probe.py`（111 行）；`docs\low-memory-tool-map-v1.md:153-159`
- **做什么（原文）**："输入：`RangeReader`、expert/layer key、按字节预算；输出：gate/up/down 权重和 scale 的**原始 bytes**，bounded host LRU 命中/淘汰统计。"
- **结论（原文 L158）**："**可作为组件**；与 GPU cache 分离，**无异步预取、page fault、MXFP4 解码和 fused decode/GEMM**，不能替代完整 runtime。"

### C8. 精确 range 读取原语（不映射整 shard）★

- **位置**：`tools\mimo_range_reader.py`（239 行）；`docs\low-memory-tool-map-v1.md:129-135`
- **原文**："只读 header 后 seek/read 目标 tensor，**不映射整个 shard**"；"直接降低分析阶段的映射范围、RSS 和 Windows 页缓存压力；**是自定义专家页的最小 I/O 原语**。"
- **注意**：`pager-component-reuse-v1.md:23` 特别标注"`raw/u8/f32/bf16` 多为整 tensor；**bf16 路径转 float32，不能用于 bit-preserving upload**"。

### C9. `mimo_resource_policy.py`：硬护栏常量（24 行，可直接抄）★★

- **位置**：`tools\mimo_resource_policy.py`；原文 `docs\low-memory-tool-map-v1.md:122-127`
- **原文**："常量护栏：`MAX_GPU_QKV_BATCH_TOKENS=512`、`DEFAULT_PREFILL_TOKENS=128`、`DEFAULT_EXPERT_CACHE_MIB=256`、`MAX_MOE_PROBE_ROWS=512`。……**可直接复用**作为低资源 profile 的默认护栏。"
- **对我们的用途**：直接抄进我们自己的 probe 脚本，避免一次把长上下文塞进 GPU。
- **集成成本**：**极低**。

### C10. 记忆网关（把历史放 SSD，控制上下文增长）★★

- **位置**：`D:\aimx\runtime\nex_memory_gateway.py`（597 行）
- **自述（L3-13）**：
  > "这个网关不改 Nex 的权重，也不把另一个模型塞进显存。它位于 OpenCode 与 llama-server 之间……精确事实原样落到 L3（SQLite/FTS5，SSD 上），不把整段历史永久塞进 KV；只用 CPU 标准库做检索、LRU、背压，绝不额外占用 GPU；上下文超出预算时保留系统提示和最近消息，把旧消息外置后按词法相关性召回；上游请求与流式响应尽量原样转发，网关挂掉时可以直接切回 8083。"
- **默认值（L34-42）**：`DEFAULT_UPSTREAM=http://127.0.0.1:8083`、`DEFAULT_DB=C:\aimx\runtime\memory.sqlite3`、`DEFAULT_TARGET_TOKENS=60000`、`DEFAULT_RECENT_MESSAGES=10`、`DEFAULT_MEMORY_CHARS=6000`、`DEFAULT_MAX_RECORDS=100000`。
- **判断（原文 `low-memory-tool-map-v1.md:95`）**："**可直接复用（上下文层）**。它能降低 prompt/prefill token 和历史 KV 增长，但**不减少模型权重显存**、专家读流量或 GA KV 的页缺失；**不能替代 KV page store**。"
- **集成成本**：**低**（起一个 HTTP 代理）。

### C11. 前端上下文治理（OpenClaw 生态，选型参考）

- **位置**：`C:\c\AI\longxia\src\context-engine`（registry.ts 25.6KB、types.ts 17.9KB、quarantine-health.ts 等）、`C:\c\AI\longxia\extensions\active-memory`（index.ts 23.5KB、recall.ts、session-policy.ts、trigger-recall.ts、transcript-watch.ts）
- **做什么**：【原文】`active-memory/openclaw.plugin.json`："Runs bounded pre-reply memory retrieval and implements per-agent Remember across conversations"。
- **对我们的用途**：有测试覆盖的参考实现（`active-memory/index.test.ts` 202.6KB）。**但它解决的是 agent 记忆，不是 KV/权重内存**。
- **集成成本**：**高**（TypeScript/OpenClaw 插件体系，与我们的 C++/llama.cpp 栈不同）。

---

## 5. 目标 D：高速 —— 现有资产

### D1. 前缀预热（prompt cache warmup）★★

- **位置**：`D:\aimx\runtime\warm_nex_prefix.py`（76 行）
- **做什么（L3）**："Warm the last known DSH system/tool prefix into llama-server's KV cache."；读取 `C:\aimx\runtime\dsh-prefix.json` 里最近一次 DSH 请求的 messages（含完整 system + tools schema），向 8083 发一次真实短 warmup 促使 prompt cache 命中；`L41` 若 `saved_at` 超过 14 天则跳过。
- **判断（原文 `low-memory-tool-map-v1.md:104`）**："**可直接复用（服务层）**，但**不是显存节省器**，也不能预热不存在的专家页。需把 warmup 请求的 SSD、TTFT 和 cache hit 单独记账。"
- **对我们的用途**：**DSH 场景下首字延迟最直接的抓手**——我们每次请求都带巨大的 system+tools 前缀，预热后只处理新增 token。
- **集成成本**：**低**。

### D2. 相关配置与预算（阶段 B）

`D:\aimx\docs\extreme-local-deployment-plan.md:165-173`：

- "**前缀缓存**：固定系统提示和工具描述使用 llama.cpp prompt/KV cache；同一会话不重复 prefill。单槽先把 `--cache-ram` 设为 **2048–4096MiB**，避免默认 8GiB 长期占用过多主存；缓存只降低后续重复前缀的 prefill，**第一次 21K token 仍要计算**。"
- "**无额外模型的 n-gram speculative**：……当前 llama.cpp 可从 `--spec-type ngram-mod` 开始，候选参数为 `--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64`；**它不改变模型能力**，接受率和收益以实测为准。"
- "**真正的 speculative draft**：后续只选择同 Qwen tokenizer、同 chat template、训练目标对齐的 0.5B–1.5B draft；**小梦 B0 因 tokenizer 不一致不能直接作为 token-level draft**。"
- KV 预算（L173）："`q4_0` K/V 约 **5.625KiB/token**，32K/64K/131K/262K 上下文约为 **180/360/720/1440MiB**，再加约 **63MiB** 的固定 SSM 状态和图缓冲。相同窗口使用 F16 K/V 大约是 q4 的 **3.56 倍**。"

### D3. DSH 实际接入记录 ★

`D:\aimx\docs\dsh-desktop-integration.md:21-45`：

- 已验证：`dsh --profile headless "只回复：AIMX连接成功"` → 退出码 0，返回正确文本；请求经过 8082 → 8083 完成。
- L43-45（性能说明原文）："DSH 会发送较大的系统提示和工具目录。第一次新会话仍要预填充固定前缀；原生 DSH compaction 和 tool-result pruner 已重新打开，网关还会把旧记录放 SSD，避免会话越做越慢。模型服务默认 262K 上限、Q4 KV 和 **7.9 GiB 左右的 GPU 工作集**；相同前缀被 llama.cpp 缓存后，后续请求只处理新增 token。需要极限省 RAM 时可加 `-NoKvOffload`，把 KV 分页到主机内存，但输出会慢一些。"
- **对我们的用途**：**"262K + Q4 KV + 7.9GiB GPU 工作集"是一个已经跑起来的真实配置**（模型是 Nex-N2.5-mini），可作为我们手上 27B 的对照起点。

### D4. Vulkan 自定义 compute kernel 全套（60+ shader，可直接抄）★★★

- **位置**：`D:\NexModels\research\mimo-v2.6\exact-runtime-prototype`（**实测 240+ 文件**）
- **可直接复用的 shader（GLSL `.comp` + 已编译 `.spv` 成对存在）**：

  | 类别 | 文件 | 说明 |
  |---|---|---|
  | **KV/页 + online softmax** | `attention_layer0_ga_page_state.comp/.spv`（7.6KB/13.5KB）、`vulkan_global_page_executor.cpp`（48.8KB，`:239-370` 为 PAGEG/PAGEGF 状态机） | **全局 attention 的旋转 BF16 K/V 页上传 + online softmax 状态机**，`flags RESET/CONTINUE/FINAL` |
  | SWA ring | `layer2_kv_append_ring_bf16.comp`、`layer2_kv_swa_read_bf16_workgroup_sink.comp`、`mimo_swa_attention_bf16_sink.comp` | 128 窗口 ring + sink bias |
  | QKV+RoPE+KV append | `mimo_qkv_bf16_rope_kv_append.comp`（4.8KB/10.6KB） | 融合 QKV 投影 → RoPE → KV 写入 |
  | 页查找/页管理 | `mimo_dynamic_page_lookup.comp`、`mimo_continuous_page_manager.comp`、`mimo_page_manager_request.comp` | 动态页表查找 + 连续页管理器 |
  | **量化 GEMM** | `mxfp4_gemm_paged.comp`、`mxfp4_gemm_page_lookup.comp`、`mxfp4_gemm_tiled.comp`、`mxfp4_gemm_reference.comp`、`fused_mxfp4_gemm_vulkan.comp` | MXFP4 分页/查表/tiled GEMM |
  | F8 GEMM | `f8_e4m3_gemm.comp`、`f8_e4m3_gemm_bf16_packed.comp`、`f8_e4m3_gemm_bf16_semantic.comp`、`f8_e4m3_gemm_tiled_candidate.comp`、`f8_e4m3_gemm_unroll4.comp` | E4M3 权重 + 打包 BF16 输出 |
  | BF16 GEMM 调优 | `bf16_gemm.comp` / `_tiled` / `_fulltile` / `_halftile` / `_unroll8` | **同一算子的 5 种 tile/unroll 变体**，用于选型 |
  | Router | `mimo_router_gemm_tiled.comp`、`mimo_router_topk_packed_bf16_t1.comp`、`mimo_selected_expert_route_adapter.comp`、`mimo_top8_weighted_combine.comp` | 路由 GEMM + top-8 + 加权合并 |
  | RMSNorm/残差/SwiGLU | `layer0_input_rmsnorm_packed_bf16.comp`、`layer0_residual_rms_reduce_bf16.comp`、`layer0_rms_apply_packed_bf16.comp`、`layer0_swiglu_bf16.comp`、`mimo_swiglu_f32.comp` | 逐算子 kernel |

- **配套 C++ host 端**：40+ 个 `vulkan_*.cpp`（含 `vulkan_f8_server.cpp` 33KB、`vulkan_mxfp4_server.cpp` 45.4KB、`vulkan_device_local_cross_dispatch_sync_probe.cpp` 174.5KB），以及已编译 `.exe`（可直接跑）。
- **SPIR-V 静态审计工具**：`tools\audit_spirv_vulkan_compatibility.py`（204 行）；已有反汇编产物 `C:\AI\tmp_spv_audit` 下 9 个 `*.dis` 与 `C:\AI\lookup.spv.txt`（`OpCapability Shader`，`LocalSize 64 1 1`，含 `fp4_value`/`packed_u8`/`scale_u8` 函数名）。
- **对我们的用途**：**这是我们做 Vulkan 侧任何事的最短路径**——不要从零写 GLSL。特别是：
  1. `attention_layer0_ga_page_state.comp` = "KV 分页 + online softmax"的现成实现；
  2. `mxfp4_gemm_paged.comp` / `f8_e4m3_gemm*.comp` = 量化权重 + 分页 GEMM；
  3. `bf16_gemm_*` 五变体 = 性能选型模板。
- **集成成本**：**中**。shader 是独立 GLSL，host 侧 C++ 也现成，但要把它们接到 llama.cpp 的 `ggml-vulkan` 后端仍需适配。
- **证据强度**：【原文】（文件与行号）+【未实测】（本报告未运行任何 shader）。

### D5. Vulkan 实测：Vulkan vs CPU 的真实倍率 ★★

`C:\AI\翻译器幻\docs\GPU加速实测与选型.md:34-36`（原文）：

> "真正值得用 GPU 的是**大模型类负载**：同一张 RX 6800 XT 上 `llama.cpp` Vulkan 的 **prompt 吞吐是 CPU 的 4.0 倍、生成吞吐 1.68 倍**。"

同文档 L30-32 的**反向教训**（原文）：

> "**不要把 OCR 与翻译推理搬去 GPU。** 在本项目的真实批量（4–16 条文本 / 单个小 ROI）下，GPU 方案比现有 CPU 方案慢 **3–20 倍**；原因是这两个负载都**不适合 GPU**（自回归解码的小 kernel 启动开销、OCR 模型在 GPU 上的固定 dispatch 开销），而不是"GPU 不行"。"

同文档 L74-90 的根因（原文）：

- "**自回归解码 = 每步一个极小张量**。DirectML 的 `batch16_enc_ms` 只有 28.2 ms（编码器很快），但 `batch16_dec_ms` 高达 **684.9 ms**——解码每一步都要一次 kernel 启动 + 同步。"
- "`io_binding` 无效（431.8 → 426.5 ms）：瓶颈是 kernel 启动，不是 host↔device 拷贝。"
- "**ORT 默认线程数是坑**：首测 ONNX CPU 得 402 ms，改成 `intra_op_num_threads=2` 后 **54.5 ms（7.4×）**。任何 ORT 对比都必须先扫线程数，否则会得出错误结论。"

- **对我们的用途**：4.0×/1.68× 是本机 Vulkan 加速的**实测参考**；"小张量自回归负载 GPU 反慢"是对我们"要不要给小算子写 kernel"的**否决性教训**。
- **证据强度**：【原文】（该文档 L6 自带标注体系：【实测】/【推断】/【未实测】）。

### D6. 量化工具链（llama.cpp 侧）★★

- **位置**：`D:\aimx\build\llama-vulkan\bin\Release` 下 `llama-quantize.exe`、`llama-imatrix.exe`、`llama-gguf.exe`、`llama-gguf-split.exe`、`llama-gguf-hash.exe`、`llama-export-lora.exe`、`llama-lookup*.exe`、`llama-speculative.exe`、`llama-perplexity.exe`、`llama-bench.exe`、`test-quantize-fns.exe`、`test-quantize-perf.exe`（实测目录列表）
- **量化代码位置**：`D:\aimx\src\llama.cpp\src\llama-quant.cpp`（mtime 2026-09-27 18:03，**属于被本地修改的文件之一**）
- **Nex 侧工具**：`D:\aimx\tools\nex_model_converter`：`build_calibrated_groups.py`、`capture_nex_hidden.py`、`convert_nex_moe.py`（支持 `functional-kmeans`、显式 `--groups-file`、shared-router 物理专家库）、`fit_group_down.py`（**已判定失败**）、`make_identity_map.py`、`expert-q4.types`
- **LoRA/导出**：`llama-export-lora.exe` 存在（【未实测】未运行）。
- **MiMo 侧 MXFP4 解码/量化**：`D:\NexModels\research\mimo-v2.6\tools\expert_rewrite_math.py`（373 行）、`mimo_factorized_converter.py`（374 行）、`audit_mxfp4_source_contract.py`（172 行）；参考实现在 `C:\AI\tmp_mxfp4.py`（33.5KB）、`tmp_quant_utils.py`（34.5KB）、`tmp_oracle_mxfp4.py`（73.7KB）（**溢出产物，未逐行核实**）。

### D7. `pocs/vdot` 与 `app/`：llama.cpp 上游新目录

- **位置**：`D:\aimx\src\llama.cpp\pocs\vdot\vdot.cpp`（13.5KB）、`q8dot.cpp`（5.4KB）；`app\llama.cpp`、`app\download.cpp`；产物 `llama-vdot.exe`、`llama-q8dot.exe`
- **对我们的用途**：**未实测**。看起来是向量点积/Q8 点积的新探索（可能与量化 kernel 性能有关）。
- **证据强度**：【未实测】——只看到文件名与大小。

---

## 6. 其它可能有用的资产

### E1. llama.cpp 现有能力的边界清单（**避免误判，本次最省事的一块**）★★★

`D:\NexModels\research\mimo-v2.6\docs\low-memory-tool-map-v1.md:221-227`（第 5 节"llama.cpp CLI 误区，必须在接入审查中保留"，原文）：

1. "**`--cpu-moe` 不是逐专家分页。** 它把正则匹配的整组三维专家 tensor 放到 CPU；`--n-cpu-moe N` 以层为单位增加 override。CPU buffer 加载或 mmap 都没有 expert-id page fault。"
2. "**`--lazy-mode` 不是 MiMo 专家按需读取。** 只有 loader 标记 `TENSOR_READ_LAZY` 的 tensor 会进入 lazy range；当前 MiMo expert create path 没有该 flag。`auto` 还以单 tensor 约 4 GiB 为门槛；Windows mmap 的全文件预取可能扩大 I/O。"
3. "**int4 文件大小不等于运行时显存。**"
4. "**speculative decoding 需要 ABI 匹配。**……工具存在不构成加速证据。"
5. "**prompt cache/KV cache 不能隐藏模型权重成本。**"

`kv-paging-audit.md:155-161`（"实现问题，当前 llama.cpp 尚未提供"，原文）：

- "`llama_kv_cache` 只把完整 `[dim,kv_size,n_stream]` tensor 分配到 CPU/GPU backend buffer；**没有 SSD page store 或异步 range API**；"
- "`llama_kv_cache_iswa` 只构造 base + SWA 两个完整 cache，SWA ring 仅做 cell 复用和 256 padding；"
- "`ggml` graph 的 `get_k/get_v` 看到的是完整 cache view，**graph scheduler 没有 page fault/retry**；"
- "state read/write 是显式 checkpoint 序列化，**不是按需恢复**；"
- "因此**不能用现有 `--ctx-size`、mmap 或 `--lazy-mode` 选项代替 KV page runtime**。"

`pager-component-reuse-v1.md:48-54`（"不能直接接入"，原文）：

- "PAGEGF payload 是已旋转 K/V rows，带 query state 语义，**不能装 packed F8/MXFP4 weight**。"
- "page scheduler 的 LRU 数字不是实际 GPU/RAM hit。"
- "llama_mmap 的 whole-file mapping **不是 source page cache**；OS page fault 不能替代 model index、page identity、bounded slot ownership。"
- "RangeReader.bf16/bf16_rows 返回 float32；上传路径使用 raw_range 原始 bytes。"
- "**KV token page identity（model/layer/sequence/kind/RoPE/token interval）和 weight page identity（shard/tensor/payload page/source hash）必须分开。**"

### E2. hidden 采集 C API（可复用，用于校准/门禁）★★

- **位置**：`D:\aimx\tools\nex_model_converter\capture_nex_hidden.py`
- **做什么（L3-12 原文）**："Capture real Nex per-layer hidden inputs through the llama C API."；输出 `[samples, hidden]` float16 + JSON 元数据 sidecar。
- **关键 API（实测行号）**：
  - `L33 ModelParams` / `L55 ContextParams` / `L97 Batch`（ctypes 结构体）
  - `L109 configure_api(lib)`：`llama_backend_init`、`llama_model_default_params`、`llama_context_default_params`、`llama_model_load_from_file`、`llama_init_from_model`、`llama_model_get_vocab`、`llama_tokenize`、`llama_batch_get_one`、`llama_decode`、`llama_get_memory`、`llama_memory_clear`
  - **`L138 lib.llama_set_embeddings_layer_inp.argtypes = [C.c_void_p, C.c_uint32, C.c_bool]`**
  - **`L140-141 lib.llama_get_embeddings_layer_inp.argtypes = [C.c_void_p, C.c_uint32]` / `restype = C.POINTER(C.c_float)`**
- **注意**：这两个 API 与 DFlash layer-input capture 补丁同源。`dflash-mimo-patch-audit.md:67` 原文："`llama_set_embeddings_layer_inp()` 已经允许 `lid == n_layer`（`src/llama-context.cpp:1238`），因此 final slot 70 在 70 层 target 上是合法的"；`:66`："如果只加入循环内捕获而不加入循环后的 final 捕获……仍会在 `set_outputs()`/`extract_layer_inputs()` 失败；**两处必须同时存在**"。
- **产物**：`C:\aimx\models\nex\experiments\Nex-N2.5-mini-calibration-hidden.npz`（"从中文、数学、代码、工具和长上下文提示采集 **694 个 token**"，`nex-root-principles-report.md:59`）
- **对我们的用途**：**做逐层 hidden 门禁/校准的现成 C API 采集器**。我们要做"无损性验收"就必须能拿每层 hidden 做对照。
- **集成成本**：**低**（Python ctypes，无需重编；但依赖带这两个 API 的本地 llama.cpp 构建）。

### E3. 候选门禁框架（1033 行的统一 gate）★★

- **位置**：`D:\NexModels\research\mimo-v2.6\tools\mimo_candidate_gate.py`（**1033 行**，该目录最大脚本）
- **配套**：`mimo_full_executor_failure_gate.py`（52）、`mimo_shared_executor_failure_gate.py`（57）、`mimo_executor_parameterization_gate.py`（121）、`mimo_persistent_executor_malformed_job_gate.py`（144）、`audit_mimo_runtime_contract.py`（191）、`build_mimo_runtime_manifest.py`（187）、`audit_mimo_artifact_naming.py`（222）
- **数据流/契约审计**：`mimo_dataflow_closure_audit.py`（356）、`mimo_dataflow_consistency_audit.py`（81）、`mimo_same_device_activation_boundary_audit.py`（285）
- **对我们的用途**：**"候选必须有门禁、失败必须 fail-closed、指标必须并列对照组"这套工程骨架已有 1000+ 行实现**。可直接借其门禁结构与命名契约（`mimo-artifact-naming-contract-v1.md`）。
- **集成成本**：**中**（Python，但与 MiMo 数据格式强耦合）。

### E4. 数值/资源度量与下载工具

- `D:\NexModels\research\mimo-v2.6\exact-runtime-prototype\measure_resources.py`（16.3KB）+ `resource-measurements.json`（18.9KB）：资源测量的**现成脚本 + 基线数据**。
- `tools\mimo_stream_analyzer.py`（112）、`profile_mimo_index.py`（231）（`index-profile-final.json` **34.7 MB**）。
- `D:\aimx\scripts\bench_nex.py`：Nex bench 脚本（【未实测】未读内容）。
- **`D:\aimx\scripts\hf_range_download.py`、`hf_curl_range_parallel.py`（189 行，`--workers` 默认 4、上限 16，chunk 最小 16MB，带 done-set 断点续传状态文件）**：大模型并行分块下载。对 T1（下载 35B）有直接价值。

### E5. Vulkan/OpenCL 自定义 kernel 的工程纪律（Gabor 贡献件，含 3 个已修 bug）★★

- **位置**：`C:\AI\技术分享\贡献件_GPU-Gabor加速器\接入说明.md`（196 行）、`src\gpu_gabor.py`（369 行）、`tests\test_gpu_gabor.py`（151 行）
- **实测加速（原文 L14-21）**：

  | 分辨率 | CPU 可分离 Gabor | GPU | 加速 |
  |---|---|---|---|
  | 320px | 19.8 ms | 5.5 ms | 3.6× |
  | **1080p 原生** | **1114 ms** | **62 ms** | **18×** |

  等价性（L46-53）：`energy` 最大绝对差 **3.58e-07**，8 个 `dirs` 平面 **2.69e-07**（float32 舍入级 → drop-in 替换）。
- **三个已修 bug（可迁移的教训，原文 L131-157）**：
  1. "**相关 ≠ 卷积**（最危险）：kernel 内必须是 `k[ksize - 1 - i]`，不是 `k[i]`。……后果：8 个 `odd` 方向平面**全部精确反号**，而 `energy` 因为读 `|odd|` 且 `B_cross` 含两个 G1 因子（符号抵消）**完全正确**。**只验 `energy` 发现不了这个 bug。**"
  2. "**kernel buffer 不能用长度做键**：`G0/G1/G2` 在同一 sigma 下长度相同（7/13/25/49）但值完全不同。用 `size` 做缓存键会让后上传的核覆盖先上传的，**实测数值差 1.77**。键必须是 `(sigma, name)`。"
  3. "**边界是 reflect，不是 clamp / mirror**"：reflect 2.384e-07 ✅ / mirror 5.775e-01 ❌ / nearest（= GPU clamp 采样）9.868e-01 ❌。
- **回退纪律（原文 L97-100）**：合法回退 = 枚举不到可用 GPU → 走 CPU，但必须通过 `gabor_device_status()` 可查询；**非法回退 = GPU 已选中却在运行中抛错 → 静默换 CPU**（"这会让同一会话的观测**不可复现**，必须向上抛出"）。
- **"不要硬编码设备索引"（L121-123）**：本机 gfx1030 完成 2M 像素逐元素 kernel 用 **0.053 ms**，Intel UHD 770 用 **0.251 ms**（差 4.7 倍）。
- **对我们的用途**：18× 是**图像类可分离卷积**的 GPU 收益上限参考（注意不是 LLM）；三个 bug 是**GPU kernel 数值验收**的具体陷阱；"静默回退非法"与我们的 fail-closed 原则一致。
- **集成成本**：**低**（读文档）；代码是 OpenCL 不是 Vulkan，**不能直接用于 llama.cpp**。

### E6. 外部记忆的四种现成形态（选型参考）

| 形态 | 位置 | 做什么 | 集成成本 |
|---|---|---|---|
| Python/SQLite-FTS5 网关 | `D:\aimx\runtime\nex_memory_gateway.py` | OpenAI 兼容代理 + 词法召回 + token 预算 | **低** |
| TS/LanceDB 向量召回 | `C:\c\AI\longxia\extensions\memory-lancedb`（index.ts 25.8KB、embeddings.ts 16.3KB、memory-policy.ts 8.4KB；README 原文："LanceDB vector storage and hybrid memory retrieval"，提供 `memory_store` / `memory_recall` / `memory_forget`） | 持久化长期记忆 + 向量/混合检索 | **高** |
| TS/active-memory 预回复召回 | `C:\c\AI\longxia\extensions\active-memory` | "bounded pre-reply memory retrieval" | **高** |
| Python/记忆治理（候选切片） | `C:\AI\WorkBuddy\src\xiaomeng\memory\governance.py`（178.9KB）、`consumer.py`（66.2KB）、`governance_journal.py`（29.4KB） | 逐记录治理状态（ACTIVE/QUARANTINED/REVOKED/EXPIRED/DELETED/CONFLICT_OPEN/SUPERSEDED）、TTL、冲突拒绝（"refuses to average or vote them"）、append-only journal | **高** |

- **注意**：`governance.py:1-30` 自述明确写着 **"CANDIDATE / INFRASTRUCTURE-ONLY SIMULATION-ONLY"、"not production E2E"、"cannot originate a model, publish anything, delete a ledger fact, or execute a real action"**。**引用时不能把它说成生产能力。**

### E7. `D:\通用智能`：与 LLM 服务无关，但**方法论资产**值钱

- **位置**：`D:\通用智能`（51 个模块 + docs 下大量预登记/裁定文档）；`README.md` 原文：
  > "**唯一成绩判据**：`python train.py --arm learn` 的末段正确率**高于两个基线**（纯随机 0.25 / 不学习臂 约 0.25）。「机制接通了」「覆盖率上升了」「某个字段可读了」——**一律不算成绩**。"
- **失败记录的写法**（`docs\G3-失败-结构审查-20260927.md:9-37`）：raw 文件路径 + **SHA256**（`fd081a62...`）+ 独立重算 SHA256 + 结构错误数 0 + 行为 falsifier 数 1 + 裁定 `FAIL_G3` + 固定 HEAD commit + 预算；主分数表三 seed 全列。
- **一个几乎必然踩到的坑**（`core\scheduler.py:24-35` 原文）：
  > "`last_tick` 用 `time.time_ns()`（**不是 0**），四个尺度**都在 `__init__` 里**初始化为"现在"……若初值为 0：`now_ns - 0` 是 1.7e18 量级，四个尺度全部 ≥ 各自 interval，于是 `run()` 的第一次循环会**同时**触发 FAST / MEDIUM / SLOW / ULTRA_SLOW 四个回调。……把"30 天尺度"在程序启动的第 0 纳秒就消耗掉。"
- **对我们的用途**：**不是 LLM 技术**，但"预登记 → 施工 → 裁定 → 失败归因"流程 + "唯一成绩判据"纪律，是我们写门禁报告时最好的模板。
- **集成成本**：**零**（方法论）。

### E8. 被扫到但**判定为不相关**的项目（明确排除，避免后续重复排查）

| 位置 | 是什么 | 判定 |
|---|---|---|
| `C:\AI\小梦2`（`p1_ledger.py` 210.7KB、`adaptive_core.py` 283.2KB）、`C:\AI\新版小梦`（`brain_kernel\adapter.py` 76KB）、`C:\AI\千问工作`、`C:\AI\WorkBuddy` | 数字生命/主体实验的 Python 单体（ledger、连续观测、桌面环境、记忆治理） | 与 LLM 推理性能无关；仅记忆治理可参考（E6）。注意 `新版小梦\src\xiaomeng\brain_kernel\sparse_expansion.py:26-34` 的 `SparseCode`（"Bounded dense storage with an explicit active support set"）是自研脑核的稀疏编码，**不是 LLM 权重稀疏**，不能误用 |
| `C:\AI\翻译器幻`（C++，`main.cpp` 102.4KB、`overlay_window.cpp` 125.4KB） | 屏幕取词翻译器 | 只有 `docs\GPU加速实测与选型.md` 有价值（D5）；原文 L12："产品里**没有任何 CUDA / Vulkan / ROCm / DirectML 代码**" |
| `C:\AI\通用智能`、`C:\AI\飞脑研究`、`C:\AI\脑数据`、`C:\AI\训练资料` | 训练语料/脑数据/实验残留 | 不相关 |
| `C:\AI\归档*`、`C:\AI\升级`、`C:\AI\mind-v3d-doc-backup-20260927`、`C:\AI\tmp*` | 归档/备份/上一轮 MiMo 溢出 | 不相关（`tmp_mimo_vllm_*.md`、`tmp_mxfp4*.py` 是 MiMo 上游参考实现，D6 已列） |
| `D:\ai\xiaomeng_brain` | llama.cpp 早期基准残留 | 唯一可抄数字（`bench_final.log`，llama-cpp-python 0.3.34）：0.5B Q4_K_M prompt 186.8 tok/s、生成 81.2 tok/s；1.5B Q4_K_M prompt 148.0 tok/s、生成 33.7 tok/s。**与本次目标无关，仅存档** |
| `D:\models` | `llama.cpp` 历史包（b5534/cpu/vulkan zip）、`qwen2.5-0.5b-q4_k_m.gguf`、`OllamaSetup.exe` | 已有更新的 `D:\aimx\build\llama-vulkan`，**不必用** |
| `C:\图吧工具箱`、`C:\理想游戏`、`C:\迅雷下载`、`C:\XboxGames` | 无关软件 | 排除 |

---

## 7. 失败记录汇总（**这一节最值钱，别重复踩**）

| # | 失败/教训 | 位置 | 原文摘录 |
|---|---|---|---|
| F1 | **专家逐元素平均/合并 → 能力崩**（3 次实测） | `D:\aimx\docs\nex-root-principles-report.md:48-54` | "E64 shared-router + medoid + Q4：约 5.6 GiB，能加载，约 87 tok/s，**但算术输出错误**……E128 使用真实 hidden 聚类后……**仍未通过算术门禁**。" |
| F2 | **只拟合 down 投影 → 严重欠定，MSE 数千** | 同上 `:65-67` | "E128 每个物理组在 top-8 中平均只被激活约 7.7 次，拟合问题严重欠定；报告中的组内相对 MSE 最高达到**数千**" |
| F3 | **已量化 GGUF 二次量化 ≠ 无损** | `D:\aimx\docs\extreme-local-deployment-plan.md:13` | "只能作为实验副本，**不能当成无损转换**" |
| F4 | **int4 省的是磁盘，不是显存** | `low-memory-tool-map-v1.md:75` | "当前 B0LM load 路径**先完整反量化到 fp16**……不保证运行时显存下降" |
| F5 | **`--cpu-moe` / `--n-cpu-moe` 不是逐专家分页** | `low-memory-tool-map-v1.md:223` | "CPU buffer 加载或 mmap 都没有 expert-id page fault" |
| F6 | **`--lazy-mode` 不会让专家按需读** | `low-memory-tool-map-v1.md:224` | "当前 MiMo expert create path 没有该 flag" |
| F7 | **`llama_kv_cache` 没有 SSD 分页能力** | `kv-paging-audit.md:157-161` | "没有 SSD page store 或异步 range API……graph scheduler 没有 page fault/retry" |
| F8 | **纯 LRU 对逐 token 全历史扫描无效** | `kv-paging-audit.md:102` | "纯 LRU 会在逐 token 生成时形成全历史扫描，必须使用 scan-aware policy" |
| F9 | **KV 页不记 RoPE variant → 静默数值错误** | `kv-paging-audit.md:186` | "可能出现数值错误而不是立即 OOM；必须 fail-closed" |
| F10 | **SWA sink bias 不是 token，不能进 page payload** | `kv-paging-audit.md:76` | "不是 KV token，不应落入 page payload" |
| F11 | **SWA 物理 cell 是 256 对齐，不是 128** | `kv-paging-audit.md:187` | "实际 backend buffer 通常 ≥75 MiB（还随 `n_ubatch` 增长）" |
| F12 | **KV 容量公式曾多乘一个 2** | `kv-paging-audit.md:10` | "10240 只对应 F32 cache" |
| F13 | **模拟 page hit ≠ 真实命中率** | `page-scheduler-report.md:60` | "These numbers are not cold SSD throughput, TTFT, TPOT, or a quality result" |
| F14 | **小张量自回归负载搬到 GPU 会慢 3–20×** | `翻译器幻\docs\GPU加速实测与选型.md:30-32` | "GPU 方案比现有 CPU 方案慢 3–20 倍" |
| F15 | **`io_binding` 不能解决 kernel 启动瓶颈** | 同上 `:86` | "瓶颈是 kernel 启动，不是 host↔device 拷贝" |
| F16 | **ORT 默认线程数会得出错误结论** | 同上 `:89` | "首测 ONNX CPU 得 402 ms，改成 `intra_op_num_threads=2` 后 54.5 ms（**7.4×**）" |
| F17 | **GPU kernel 符号翻转只验聚合量发现不了** | `贡献件_GPU-Gabor加速器\接入说明.md:131-139` | "8 个 odd 方向平面全部精确反号，而 energy……完全正确。**只验 energy 发现不了这个 bug**" |
| F18 | **GPU kernel 缓存用长度做键 → 数值差 1.77** | 同上 `:141-145` | "G0/G1/G2 在同一 sigma 下长度相同（7/13/25/49）但值完全不同" |
| F19 | **GPU 默认 clamp 边界等价于 nearest，是错的** | 同上 `:147-155` | "mirror 5.775e-01 ❌；nearest（= GPU clamp 采样）9.868e-01 ❌" |
| F20 | **GPU 运行中静默回退 CPU = 观测不可复现** | 同上 `:97-100` | "❌ **非法回退**：GPU 已选中却在运行中抛错 → 静默换 CPU" |
| F21 | **硬编码设备索引会选错卡** | 同上 `:121-123` | "gfx1030 ……0.053 ms，Intel UHD 770 ……0.251 ms（差 4.7 倍）" |
| F22 | **`git checkout` 会丢掉本地 llama.cpp 补丁**（本报告新增风险项） | `D:\aimx\src\llama.cpp\.git\logs\HEAD` 只有一条 clone 记录；`llama-model.cpp` mtime 2026-09-27 18:48 vs 基线 11:53 | 【推断】本地改动未提交 |
| F23 | **只做循环内 layer-input 捕获会让 final slot 失败** | `dflash-mimo-patch-audit.md:66` | "两处必须同时存在" |
| F24 | **page_keys 绝对偏移 vs payload-relative 不能混用** | `pager-component-reuse-v1.md:25` | "**不能静默混用**" |
| F25 | **权重页 identity 与 KV 页 identity 必须分开** | `pager-component-reuse-v1.md:54` | "必须分开" |
| F26 | **调度器时间基准初值不能为 0** | `D:\通用智能\core\scheduler.py:30-35` | "把"30 天尺度"在程序启动的第 0 纳秒就消耗掉" |
| F27 | **未提交的工作树 ≠ 已提交版本** | `D:\通用智能\docs\现状-一页纸-20260926.md:3-16` | "修它的那 4 行一直躺在工作树里、从没被提交" |
| F28 | **"零误差"可能是回退造成的假象** | `activation-operator-prototype\report.md:92` | "It is not evidence that the low-rank residual generalizes." |
| F29 | **这批资产的一致状态是 `runtime_ready=false`** | 多份报告 | `kv-paging-audit.md:174`、`ffn-paged-wiring-v1.md:3`、`low-memory-tool-map-v1.md` 全表 |

---

## 8. 针对四个目标的落地建议

### 8.1 优先级排序（按收益/成本）

| 优先级 | 动作 | 依据 | 成本 | 风险 |
|---|---|---|---|---|
| **P0** | 把 `D:\aimx\src\llama.cpp` 里 `nex.expert_storage_count` + `ffn_expert_map` 补丁**导出成 .patch 并纳入版本控制** | F22 | 极低 | 不做就会丢 |
| **P1** | 复用 `start-nex-mixed.ps1` 的参数纪律（`-ctk/-ctv q4_0`、`-fa on`、`--cache-prompt`、`--cache-reuse 256`、`--kv-unified`、`--fit off`）；用 `warm_nex_prefix.py` 做前缀预热 | C3、D1、D2 | 低 | 无 |
| **P2** | 把 `kv-paging-audit.md:131-142` 的 6 项 gate 抄成 **262K 验收表**（含 p95/p99 与 SSD bytes），并**先重测自己的 SSD 带宽**（冷 OS cache / 1–8MiB 合并读） | B6、B5、B8 | 低 | 无 |
| **P3** | 用 `mimo_resource_policy.py` 的四个常量做 probe 硬护栏 | C9 | 极低 | 无 |
| **P4** | 若要做 KV 分页：**抄 `kv_page_store.py` 的页头字段（尤其 RoPE variant）+ online softmax 66,560 B/query 的流式设计 + scan-aware 预取** | B2、B4、B7、B8 | 中 | 高（需 GPU 侧） |
| **P5** | 若要做权重/专家分页：按 `pager-component-reuse-v1.md` 的 5 步顺序，从 `SourceCatalog + PagePlanner + DoubleBufferedPager` 包 `SourcePager` 开始 | C4 | 中 | 中 |
| **P6** | 若要做 Vulkan 自定义 kernel：从 `exact-runtime-prototype` 找**同名现成 shader**（`attention_layer0_ga_page_state.comp`、`mxfp4_gemm_paged.comp`、`f8_e4m3_gemm*.comp`、`bf16_gemm_*`），**不要从零写 GLSL** | D4 | 中 | 中 |
| **P7** | 若要做无损压缩研究：只从 **gate-only 共享基**（rank16、独立 holdout、fail-closed 回退）起步，先补 logits/PPL/长上下文门禁 | A3、A4、E3 | 高 | 高 |

### 8.2 明确"不要做"（有实测否决）

1. **不要**对现有 APEX/GGUF 做二次量化并声称无损（F3）。
2. **不要**用逐元素平均 / 粗暴 medoid 合并专家（F1，三次失败）。
3. **不要**只拟合 down 投影（F2，MSE 数千）。
4. **不要**把 `--cpu-moe`、`--lazy-mode`、`--ctx-size`、mmap 当成 KV 分页或专家分页（F5、F6、F7）。
5. **不要**给"小张量、每步一次"的算子写 GPU kernel（F14、F15）。
6. **不要**用模拟 page hit 当成实测命中率/带宽/质量（F13）。
7. **不要**假设 GPU 上"能量对就全对"——必须逐方向平面验（F17）。
8. **不要**为了省显存把所有专家无脑放 CPU（`nex-n25-pro-localization-plan.md:75`："SSD 解决容量，不能替代显存带宽；GPU-first 是默认策略"）。
9. **不要**引用 `WorkBuddy\src\xiaomeng\memory\governance.py` 当作生产记忆能力。

### 8.3 与我们当前 27B GGUF 的关系（诚实声明）

- 本报告所有实测数字**全部来自别的模型**（Nex-N2.5-mini / MiMo-V2.6-Pro / Qwen2.5 / 小梦）。**没有任何一个数字是在 `Qwen3.8-27B-TurboFCFusion-...-Q6_K.gguf` 上测出来的**（【未实测】）。
- `C:\aimx\build\llama-vulkan` 与 `D:\aimx\build\llama-vulkan` 是**同一份构建**（junction），最终来自 `D:\aimx\src\llama.cpp` 这个**带本地补丁的工作树** → 我们手上的 `llama-server.exe` **包含 `nex.expert_storage_count` 补丁**（【推断】，未运行验证）。
- `llama-bench.exe` 在同一目录，可直接用来给 27B 建立基线（【未实测】，本报告未运行）。

---

## 9. 明确"未实测 / 不可外推"清单

1. 本报告**没有运行任何模型、任何 probe、任何 shader**；所有数字均为抄录。
2. 所有 `runtime_ready=false` 的资产（B2/B3/B4/B5/C4/C5/C6/C7、activation operator、pager）**都不能当作可用运行时**。
3. 所有"静态估算 / 分配账本"（C1 的 `--n-cpu-moe` 表、C5 的 576MiB→7MiB）**不是驱动实测**。
4. MiMo 的数字（5120 B/token/layer、12.5 GiB@262K、153 MiB/token 专家流量）**只对 MiMo 几何成立**，我们的 27B 需要重算。
5. `pocs/vdot`、`app/`、`llama-quant.cpp` 的本地改动、`C:\AI\tmp_mxfp4*.py` 等，**只看到文件存在与大小，未读内容**。
6. 本次**未执行 `git status/diff`**（避免写 `.git/index`），"本地补丁未提交"是基于 reflog + 文件 mtime 的【推断】。
7. 本次**未写任何被扫描目录**；唯一写入是 `C:\本地AI\reports\T3_tech_recon.md`。

---

## 10. 附录：扫描方法与覆盖度

主要使用的只读命令形态（全部为 `Get-ChildItem` / `Select-String` / `Get-Content`，无写入）：

```powershell
# 目录树 / 文件清单（递归、排除 .pytest-tmp / __pycache__ / .git / node_modules）
Get-ChildItem -LiteralPath '<root>' -Recurse -Force -File |
  Where-Object { $_.FullName -notmatch '\\(__pycache__|\.pytest|node_modules|\.git)\\' }

# 标题结构提取（用于快速定位要精读的章节）
$i=0; Get-Content -LiteralPath '<file>' -Encoding UTF8 |
  ForEach-Object { $i++; if ($_ -match '^#{1,4}\s') { "$i $_" } }

# 关键词定位（失败记录 / 能力边界）
Select-String -LiteralPath '<file>' -Pattern '失败|不可行|放弃|拒绝|回退|不能|runtime_ready|failed_gate' -Encoding UTF8

# junction 判定
Get-Item -LiteralPath 'C:\aimx' -Force | Select-Object LinkType, Target
```

**扫描覆盖度**：
- `D:\aimx`（= C:\aimx）：docs 8/8 读了标题与关键段；runtime 3 个 .py 读了头部与 API 面；`tools\nex_model_converter` 读了文件清单与 `capture_nex_hidden.py` 的 API 绑定；scripts 读了参数与 2 个下载脚本的 agent 面；**未读**：`src\llama.cpp` 全量（只做定向 grep）、`build` 产物内部、`runtime\memory.sqlite3`。
- `D:\NexModels\research\mimo-v2.6`：**精读** `docs\low-memory-tool-map-v1.md`（全文 249 行）、`kv-paging-audit.md`（全文 291 行）、`docs\long-context-bounded-kv-v1.md`、`docs\pager-component-reuse-v1.md`、`docs\ffn-paged-wiring-v1.md`、`page-scheduler-report.md`、`cpu-token-scheduler-audit.md`、`functional-grouping-results-layer1-2.md`、两份 activation prototype 报告；**读标题** `runtime-storage-audit.md`、`master-execution-plan.md`、`progress-2026-09-28.md`、`decision-matrix.md`、`low-power-rewrite-plan.md`、`factorization-math-audit.md`、`dflash-mimo-patch-audit.md`、`reports\mimo-v2.6-architecture-abi-map-v1.md` 等；**列清单** 165 个 tools .py + exact-runtime-prototype 240+ 文件；**未读**：各 probe 的 .json 结果体（只读文档里抄录的部分）、33MB `supervisor.log`、72MB `virtual-page-index.json`。
- `C:\AI`：重点读了 `xiaomeng-optimization-integration.md`、`GPU加速实测与选型.md`、`贡献件_GPU-Gabor加速器\接入说明.md`；**列清单** 小梦2/新版小梦/WorkBuddy/千问工作/翻译器幻 的 src 与 docs；**未读**：小梦2 的 272 个 report 子目录（抽样看标题结构）、`p1_ledger.py` / `adaptive_core.py` 等单体大文件内部。
- `C:\c\AI`：**列清单** longxia 的 memory-* / active-memory / llama-cpp / sglang / vllm 扩展与 context-engine；读了 `memory-lancedb\README.md`、`active-memory\openclaw.plugin.json`、`memory-core\index.ts` 前 40 行。
- `D:\通用智能`：读 `README.md`、`docs\G3-失败-结构审查-20260927.md` 前半、`core\scheduler.py` 前 35 行、`docs\现状-一页纸-20260926.md` 前 35 行；**未读**：`main.py`（199.7KB）、`train.py`、其余 50+ docs。
- `D:\ai\xiaomeng_brain`、`D:\models`、`C:\root`、`C:\bianshengqi`：列清单 / 环境探测，判定不相关。

---

*报告结束。所有引用均为被扫描项目的原始记录；本报告未对被扫描目录做任何写入。*


---

## 11. C:\AI 深扫补充（第二轮 · 用户指出遗漏后补做）

> 触发：用户指出 "C:\AI 里有好多项目"。第一轮我只读了 C:\AI 的少数几个目录，把其余当作"噪声/不相关"，**这个判断是错的**。
> 本节是补扫结果，并列出第一轮报告中被我判错的地方。红线不变：全程只读，唯一写入仍是本文件。

### 11.1 第一轮的三处判断错误（先认账）

| # | 我第一轮写的 | 实际情况 |
|---|---|---|
| M1 | "C:\AI 顶层还堆着上一轮 MiMo 预研的中间产物……是 D:\NexModels 工作的溢出，不是独立技术" | 顶层**散落文件**确实是溢出；但**同名目录**里藏着多个独立项目（见 11.3）。把"文件"和"目录"混为一谈是我的错 |
| M2 | 把 `C:\AI\通用智能`、`C:\AI\飞脑研究`、`C:\AI\脑数据`、`C:\AI\训练资料` 一律判为"不相关" | `通用智能` 是 **24,527 文件 / 306.9MB** 的完整项目（含 `核心模块` 下 300+ 模块、知识库 db 100MB、自己的 LM 与 SSM）；即便最终对四目标贡献有限，也不该在未读的情况下判"不相关" |
| M3 | 完全没有提到 `llm_endpoint_verify` / `gpu_mt_verify` / `offline_nmt_verify` / `xiaomeng成品\实现` / `regression-ab74536` | 这五个里 **前四个对"高速/低内存/无损方法论"有本机实测数据**，是本轮最有价值的补充（见 11.2） |

### 11.2 新发现：对四目标直接有用的资产

#### 11.2.1 ★★★ `C:\AI\llm_endpoint_verify` —— 本机 llama.cpp Vulkan 实测基准（最有价值的一份）

- **位置**：`C:\AI\llm_endpoint_verify\REPORT.md`（717 行 / 39.7KB）；脚本 `scripts\llm_bench.py`(8.2KB)、`stability.py`(6.5KB)、`probe_endpoints.py`(8.8KB)、`quality_compare.py`；结果 `results\bench_*.json`（10 份）；模型 `models\`（6.47GB）
- **本机环境（原报告 L29-42，原文）**：OS Win11 22631；CPU i5-13600K 14 核/20 线程；内存 30.8GB；独显 RX 6800 XT 驱动 32.0.21045.1000；核显 Intel UHD 770；`Vulkan0`=AMD (apiVersion 1.4.315, DISCRETE_GPU)、`Vulkan1`=Intel (1.4.323, INTEGRATED_GPU)；llama.cpp = **`llama-server 0.4.0-dev, build 10883, commit 91f6a6cf3`**（Clang 20.1.8，`llama-b10883-bin-win-vulkan-x64` 预编译包）
- **性能主表（原报告 L216-222，原文数字）**：

  | 模型 (Q4_K_M) | 后端 | 加载 ms | 显存峰值 MB | RSS 峰值 MB | 单条中位 ms | 单条 p95 | TTFT 中位 ms | TTFT p95 | 批16 ms |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Qwen2.5-1.5B | Vulkan RX 6800 XT (-np 16) | 1110.9 | **1165.4** | 1082.3 | **152.0** | 208.8 | **43.7** | 55.9 | 1007.1 |
  | Qwen2.5-3B | Vulkan RX 6800 XT (-np 16) | 1746.6 | **2141.9** | 2082 | **291.3** | 364.1 | **66.7** | 80.0 | 2064.5 |
  | Qwen2.5-7B | Vulkan RX 6800 XT (-np 16) | 3307.4 | **4617.2** | 4355.6 | **444.6** | 698.5 | **105.2** | 123.4 | 4267.4 |
  | Qwen2.5-3B | Vulkan **Intel UHD 770** (-np 4) | **9522.1** | — | — | **1359.7** | 2215.8 | **597.4** | 648.1 | **20034.1** |

- **CPU 对照（同模型同语料 `-ngl 0`，原报告 L234-237）**：1.5B 单条 261.0ms / TTFT 86.0ms → GPU **1.72×**；3B 单条 490.0ms / TTFT 147.7ms → GPU **1.68×**。
- **Ollama 同款横评（L245-248）**：qwen2.5:1.5b Vulkan0 冷启 2020.9ms、单条 145.4ms、TTFT **41.8ms**、显存 1169.2MB、RSS 1067.6MB；qwen2.5:3b 单条 273.4ms、TTFT 66.2ms、显存 2121.8MB。
- **★ 配置坑 `-c` × `-np` 乘积（L272-282，原文）**：启动日志 `srv load_model: initializing, n_slots = 16, n_ctx_slot = 256, kv_unified = 'false'`；"`-c 4096 -np 16` 意味着**每个 slot 只有 256 token 上下文**……**只剩 ~166 token 给译文**"。
  → **对我们满血 262K 的直接含义**：`-c` 是**总** KV 预算，会被 `-np` 整除。要真的拿到 262K 单序列上下文，必须 `-np 1`（或把 `-c` 开到 `262144 × np`）。**这是最容易把"262K"配成"16K"的坑。**
- **并发扩展（L286-295）**：`-np 4` 时 llama-server 1/2/4/8/16 并发 = 299.0 / 334.9 / 638.2 / 1015.4 / **2286.7 ms**；Ollama（`OLLAMA_NUM_PARALLEL:1`）= 271.5 / 341.8 / 1000.4 / 1908.1 / **3916.3 ms** → 16 并发 llama-server 快 **1.71×**，因为 Ollama 默认串行，**必须显式设 `OLLAMA_NUM_PARALLEL`**。
- **★ 网络通道实测（L47-56，原文）**：`github.com` ❌ 超时；`huggingface.co` ❌ 超时；`ollama.com` ✅ 200；**`hf-mirror.com` ✅ 200 → "GGUF 模型走这里"**；**`cdn.gh-proxy.com` ✅ 75 MB/s → "GitHub 大文件走这里"（Ollama 安装包 1.5GB/40s）**；`ghproxy.net` 0.36MB/s、`gh-proxy.com` 0.20MB/s 为慢备选。
  ⚠️ **注意时效**：该报告日期 **2026-09-10**；本轮环境事实（2026-09-30）显示 pwsh **可直连 huggingface.co**（T1 正在下 35B）。**两处不矛盾但必须并列**：镜像通道是**已验证的备用路径**，不是当前首选。
- **★ 端口探测的两段式优化（L10-21，原文）**：
  1. "**本机「端口没人监听」不会返回连接被拒绝，而是挂满超时。** 实测 6 个未监听端口 × 8 次 = 48 次全部 TIMEOUT（1500–1515ms），从未出现 `WSAECONNREFUSED`。"
  2. "**WinHTTP 的 `WinHttpSetTimeouts` 对「连不上」的端口几乎不起作用。** 配 100/200/400/1000/1500ms，实测**都是 ~2000ms** 才返回。"
  3. "**两段式探测（裸 socket 筛端口 → 只对活端口发 HTTP）把 6 个端口的探测从 7537ms 压到 306ms。**"（**24.6×**）
- **对我们的用途**：**这是我们做任何"本机 LLM 服务探测/健康检查/自动选档"时必须先读的一份**；也是把"262K 配置"配对的最直接防错清单；镜像下载通道是 T1 下载失败时的 Plan B。
- **集成成本**：**极低**（照抄常数与命令）。
- **证据强度**：【原文】（报告自带"实测/未实测"标注，L367-374 明确 NVIDIA CUDA 与 Intel SYCL 路径**未实测**）。

#### 11.2.2 ★★ `C:\AI\gpu_mt_verify` —— llama-bench 三后端对照

- **位置**：`C:\AI\gpu_mt_verify\REPORT.md`（432 行 / 25.7KB）；脚本 `scripts\bench_llama.py`、`bench_llama_ttft.py`、`mem_probe.py`、`bench_product_batches.py`、`onnx_marian_engine.py`、`export_onnx_marian.py`、`ov_marian_engine.py`；模型 3.63GB
- **llama-bench 对照（原报告 §3.5，Qwen2.5-1.5B Q4_K_M，原文）**：

  | 后端 | prefill (pp64) | decode (tg64) |
  |---|---:|---:|
  | CPU（8 线程，`-ngl 0`） | 396.8 tok/s | 34.4 tok/s |
  | **AMD RX 6800 XT（Vulkan0）** | **1580.6 tok/s（4.0×）** | **57.8 tok/s（1.68×）** |
  | Intel UHD 770（Vulkan1） | 201.5 tok/s（**0.51×**） | 16.4 tok/s（**0.48×**） |

  原文结论："对 LLM 这种大模型，AMD 卡的 GPU 加速是真实有效的（4×/1.7×）；**Intel iGPU 反而比 CPU 还慢**。"
- **显存/内存常驻（§3.6）**：CT2 CPU int8 RSS 131.6MB / 0 显存；ONNX+DirectML(6800XT) RSS 741.9MB / **独占显存 1098.3MB**；OpenVINO iGPU RSS 1262.3MB / 共享 563.2MB；llama-server+Qwen1.5B(Vulkan) RSS 1160.5MB / **独占 1292MB**。
  原文批注："DirectML 用 **1.1 GB 显存**装一个只有 ~310 MB 权重的模型 —— 因为 DML 会为每个形状缓存一份编译后的图与临时缓冲。"
- **端到端首字（§3.7）**：CT2 冷 315ms / 稳态 17.6ms；ONNX DirectML 1.9s / 77.2ms；OpenVINO iGPU **17.1s 编译** / 351.6ms；llama-server 加载 ~1.8s + 首次 1.74s ≈ 3.5s / 稳态 152.4ms（**首字 45.2ms**）。
- **★ 三个"被打脸的直觉"（附录 L411-424，原文）**：
  1. "**ONNX Runtime 默认线程数在混合核 CPU 上是灾难。** 第一次测 ONNX CPU 得到单条 402 ms……实际是 ORT 默认用满 14 个物理核，每步都在做线程同步：36.9 ms/step；改成 `intra_op_num_threads=2` 后 **7.3 ms/step**，总耗时降到 54.5 ms（**7.4× 提升**）。→ 任何 ORT 性能对比都必须先扫线程数。"
  2. "**DirectML 对小 seq2seq 模型不划算，`io_binding` 也救不了。** KV cache 留在显存几乎没变化（431.8 → 426.5 ms），说明瓶颈不是 host↔device 拷贝，而是**每步上千个小 kernel 的启动开销 + 动态形状重编译**。"
  3. "**int8 不是 CT2 快的原因。** 把 ONNX 也做动态 int8 量化后（60.3 → 39.3 ms），仍比 CT2 慢 2.2×，而且译文质量肉眼可见地退化。CT2 的真正优势是**为 seq2seq 定制的 fused kernel 与批量调度**。"
- **对我们的用途**：**4.0× / 1.68× 是本机 Vulkan 加速的实测上界**（与 `翻译器幻\docs\GPU加速实测与选型.md` 的数字一致，互为交叉验证）；"Intel iGPU 比 CPU 还慢"直接否决"用核显分担"的想法；三条直觉是**性能测量方法学**的必备前提。
- **证据强度**：【原文】。

#### 11.2.3 ★★ `C:\AI\offline_nmt_verify` —— 量化精度的实测方法论（对"无损"最直接）

- **位置**：`C:\AI\offline_nmt_verify\report\REPORT.md`（492 行 / 34KB）；40 个脚本；模型含 `opus-mt-en-zh` / `m2m100_418M` / `nllb-600M` 的 **int8 / int8_float32 / float32 三档**
- **量化对照（§6 Table 6-1/6-2，原文数字）**：

  | quant | weights MB | single med ms | batch16 med ms | RSS MB | 与 int8 译文不同的句数 |
  |---|---|---:|---:|---:|---:|
  | int8 | 79.6 | 14.4 | 54.3 | 143 | — |
  | int8_float32 | 79.6 | 14.1 | 53.0 | 144 | **0 / 30** |
  | float32 | **311.0** | **48.7** | 135.7 | **403** | 11 / 30 |

  原文结论（§6.1）："`int8` 与 `int8_float32` 在 30/30 句上译文完全一致（逐字符比对）……**float32 会改变 11/30（opus-mt）、7/30（Argos）句的译文，但既不是系统性变好，也不是变坏——是双向的**"；代价是"延迟涨 **3.4–3.5 倍**，RSS 涨 **2.8 倍**，体积涨 **3.9 倍**"。
- **★★ 一个必须避免的坑（§5.1，原文）**："我按你的要求把按键名和 `24/120` 换成 `\x01` 占位符再翻译，结果**全部崩坏**……原因是这些模型的源分词器只有 32k 英片段，**没有 `\x01` / `{{` / ``` / `__` 这些字符的片**，一旦出现就变成 unk，触发重复循环。"
  实测 sentinel 存活率：`\x01{i}\x01` **0.000**；`{{i}}` 0.000；``{i}`` 0.000；`__{i}__` 0.000/0.250；全角 `｛i｝` 0.000；**`<{i}>` 尖括号 1.000 / 0.625 ✅**
  典型崩坏：`Press Space to jump` → "点击 # # # # # # …（重复 400+ 字符）"；`Ammo 24/120` → `Ammo <unk> 0<unk>`。
  原文结论："**若要做保护层，sentinel 必须用 `<N>` 尖括号形状**（模型词表里有 `<s>`/`<unk>`/`</s>` 这类片，尖括号是它见过的形状）。"
- **对我们的用途**：
  1. 这是**"量化掉不掉质量"的正确测法**（逐字符比对 + 双向抖动判定 + 显式代价表），我们做任何"无损"声明都该照这个格式；
  2. "占位符/sentinel 必须用词表里存在过的形状"——如果我们要往 prompt 里注入结构化标记（工具调用、记忆引用、KV 锚点），**这条直接适用**。
- **集成成本**：**零**（方法论 + 现成脚本）。
- **证据强度**：【原文】。该报告 §9 有"未跑通/未完成项（诚实声明）"与 §9.1 "CT2 阻断的完整证据链"。

#### 11.2.4 ★★ `C:\AI\xiaomeng成品\实现` —— 本机唯一的 Vulkan 推理集成先例 + 显存仲裁器

| 文件 | 行数 | 做什么 | 对我们的用途 | 证据 |
|---|---:|---|---|---|
| `vulkan_backend.py` | **430** | "whisper.cpp Vulkan 后端（whisper-server 子进程包装）"；用预编译 `whisper-server.exe + ggml-vulkan.dll` 经 HTTP API 提供；docstring 原文："首选: whisper-server Vulkan（**RX 6800 XT 实测 ~8.65x 实时, large-v3**）" | **本机已有"llama.cpp 家族 + Vulkan + 子进程 HTTP"落地的成功先例**，可直接照抄进程管理/健康检查/atexit 清理模式 | 【原文】 |
| `gpu_full_pipeline.py` | **323** | OpenCL 完整视觉流水线，内联 5 个 kernel：`normalize_bgra_to_rgb → rgb_to_gray → gabor_energy → harris_corners → non_max_suppression`；预分配所有 GPU buffer "避免每帧重建"；自述 "零 CPU 参与像素处理" | 自定义 GPU kernel 的**内存生命周期模板**（预分配 + 复用 vs 每帧重建） | 【原文】 |
| `visual_compute_backend.py` | **829** | 可审计后端抽象：`VisualComputeBackend` 协议 + `BackendHealth/BackendStatus/DeviceInfo/DeviceSelector`；"OpenCL backend never changes a frame's resolution" | **"后端必须可查询实际跑在哪"的参考实现**——与我们 `runtime_ready=false / fail-closed` 原则同构 | 【原文】 |
| `resource_arbiter.py` | **712** | "统一资源账簿与仲裁器"；`DYNAMIC_VRAM_DEFAULTS` 含 `vram_budget_mb: 8192`；`acquire_gpu(blocking, timeout_s, token, vram_mb)` 拒绝码 `vram_over_budget / gpu_busy / gpu_disabled / gpu_unavailable_cpu_only`；`compute_dynamic_budget()`："前台为游戏 → budget = total - game_reserve（**对半，如 16GB→8GB 各一半**）" | **直接对应我们"资源纪律（会死机）"这条红线**：可抄它的"预算先算、超预算直接拒绝、拒绝原因可枚举"结构 | 【原文】 |
| `perf_governor.py` | **286** | 质量档 ↔ 更新频率：`l3_freq: 30 | 15 | 7.5 Hz`；`HardwareBaseline`（cpu_base_freq_mhz 等） | **"按实测吞吐自适应降档"**的模式；可用于我们的 batch/上下文自适应 | 【原文】 |
| `int4_quant.py` | **323** | "S8 int4 权重量化工具"：`GROUP_SIZE=128`（128 权重/组 × fp16 scale）、对称 `[-8,7]`、两 int4 打包进 1 字节（**0.5 B/参数**）；docstring 给出 fp16→int4 体积：**B0 0.521→0.130 GB；B2 1.936→0.484 GB** | **与 `D:\NexModels\...\low-memory-tool-map-v1.md:70-77` 对同一文件的判断一致**（省存储不确定省显存）；这里补上了精确的量化参数与体积换算 | 【原文】 |
| `lm_model.py` | **86.5KB** | 自研 B0LM（含 `slide_kv` 滑窗 KV、MTP 草稿、`speculative_decode`） | 见第一轮 A5 / `low-memory-tool-map-v1.md:61-68`：**不可直接接入** GGUF/Vulkan 栈，仅可借鉴 cache 生命周期 | 第一轮已列 |
| `device_runtime.py` / `thermal_monitor.py` / `persistent_gpu_visual.py` / `gpu_gabor_exact.py` / `gpu_gabor_harris.py` | 33.4 / — / 11.4 / 23.1 / 13.7 KB | 设备运行时、热监控、持久 GPU 视觉、GPU Gabor 精确/角点变体 | 低内存/高速的工程参考（**未逐行读**） | 【未实测】 |

- **注意**：`C:\AI\xiaomeng成品` 目录总量 **63.8 GB / 10,185 文件**（排除 build/.git/node_modules 后），是 C:\AI 里最大的项目树；本次只看了 `实现\` 的文件清单与 6 个模块的签名。`实现\complete_knowledge.json` **1.89 GB**、`knowledge_base.db` **304 MB**、`novel_knowledge.json` **190 MB**、`local_textbook_knowledge.json` **48 MB** —— **这些是大体积数据资产，不是技术资产**，但也解释了为什么这个目录这么占盘。

#### 11.2.5 ★★ `C:\AI\regression-ab74536` —— 它是 WorkBuddy 的 git worktree（第一轮完全没识别）

- **关键证据**：`C:\AI\regression-ab74536\.git` 文件内容只有一行 —— **`gitdir: C:/AI/WorkBuddy/.git/worktrees/regression-ab74536`**。
  → 它**不是独立项目**，是 `C:\AI\WorkBuddy` 在 commit `ab74536` 上的检出（`C:\AI\目录说明.txt` 也写了 "regression-ab74536：Git 工作目录，保持原位"）。
- **对我们有用的文件**：`docs\architecture\帧率优化报告.md`（21.3KB）、`docs\architecture\W4-W1全套生长机制统一设计.md`（38.8KB）、`docs\architecture\m-g4-crp-plasticity-spec.md`（28.7KB）、`docs\architecture\人类式教学训练方案.md`（20.4KB）、`scripts\m3_slicer_pilot.py`（20.6KB）、`scripts\m4_crp_pilot.py`（26.2KB）
- **`帧率优化报告.md` 里两条对我们直接有用的东西**：

  1. **★ 一个与 Gabor 贡献件矛盾的事实（必须并列记录）**。该报告 L15 原文：
     > "`backend=cpu` 为诚实降级（`fallback_reason: OpenCL GPU unavailable`，**本机无可用 OpenCL 设备**，与源树同机测量口径一致）"
     ⚠️ 而 `C:\AI\技术分享\贡献件_GPU-Gabor加速器\接入说明.md`（第一轮 E5）给的是**同一台机器**上 gfx1030 完成 2M 像素 kernel 用 **0.053 ms**、Intel UHD 770 用 **0.251 ms**。
     **两份记录互相矛盾，我没有独立验证哪一份对**（【未实测】）。可能原因：测量时间不同（OpenCL 运行时/ICD 安装状态不同）、或 Gabor 的数字来自提供方树当时的 pyopencl 环境。
     → **结论：任何依赖 OpenCL 的方案必须先在本机跑一次设备枚举确认**，不能引用任一份报告就开工。这也**加强了第一轮 E5 的纪律**："设备选择要测，不要假设"。
  2. **"启动热身不能被当成稳态性能"（L75-77 原文）**："OpenCL 首次创建上下文、编译 kernel 和分配缓冲区需要一次性成本。若在第一秒就用该成本判断持续帧率，会把健康 GPU 错误降到 30 Hz。**性能治理必须跳过启动热身，再用最近窗口和 p90 服务时间作判断。**"
     同报告给出了本机实测的空转口径：`capture_hz=59.99`、`analysis_hz=59.99`、`recent_pipeline_hz=59.95`、`performance_tier=normal_60hz`、`dropped_analysis_frames=0`。
  3. **两条"Python 在每帧热路径上"的实测代价（L65 原文）**："旧的灰度缩放逐输出像素做 Python 循环，**1080p 单帧约 225 ms**；旧 Harris 非极大值抑制还包含**约 87 ms 的双重 Python 循环**。视觉分析本身约 600 ms 的历史成本会让任何 60 Hz 捕获都失去意义。"
- **对我们的用途**：热路径上任何 Python 循环的代价是**数量级级别**的；我们的 probe/pager 若在每 token 路径上做 Python 逐元素操作，会得到同样结论。
- **证据强度**：【原文】+【未实测】（两报告矛盾未验证）。

### 11.3 C:\AI 剩余目录的准确分类（第二轮修正版）

| 目录 | 规模 | 是什么 | 对四目标 |
|---|---|---|---|
| `xiaomeng成品` | **63.8 GB** / 10,185 文件 | 小梦成品线（`实现\` 300+ 模块 + 1.89GB 知识 json + 304MB db） | **11.2.4**：vulkan_backend / resource_arbiter / int4_quant 有用；其余为 agent/多模态 |
| `小梦2` | **73.8 GB** / 840,064 文件 | 小梦2 主体（`src\xiaomeng\` + 272 个 report 子目录 + 归档） | 第一轮已判：仅记忆治理可参考 |
| `WorkBuddy` | 3.0 GB / 56,878 文件 | XiaoMeng 证据治理运行时（**主 git 仓库**，含 worktrees/regression-ab74536） | 记忆治理（第一轮 E6） |
| `归档` | **11.0 GB** / 100,938 文件 | `小梦2-历史主体根-20260919`(43,790) + `小梦2-实验根-20260922`(57,148)；含单个 **286 MB** 的 acceptance JSON | **纯历史运行数据**，无新技术 |
| `小梦` | 377 MB / 105,213 文件 | 更早一代小梦（14 个 `.pytest-*` 残留占多数）；有效代码在 `tests/` 与 `src/` | 与 WorkBuddy/新版小梦 同源，**无独有技术** |
| `通用智能` | **306.9 MB** / 24,527 文件 | "小梦"早期完整原型：`核心模块\`（300+ 模块：TTS/ASR/Gabor/active_inference/experience_store/knowledge 100MB db）+ 4 份设计 md（`小梦认知架构升级设计_受控可塑与时间折叠.md` 26.2KB、`项目现状梳理与通用智能路线_20260907.md`、`Step1_施工规划报告.md` 23.3KB） | **agent/具身方向**，对 LLM 推理性能无直接贡献。设计文档可作背景，**未逐行读** |
| `千问工作` / `新版小梦` | 125.5 MB / 74.2 MB | 小梦分支（同源）；^^新版小梦` 是 2026-09-30 最新修改的工作树 | 第一轮已判 |
| `llm_endpoint_verify` | **7.97 GB** | **11.2.1**（含 6.47GB 模型 + OllamaSetup.exe 1.5GB） | ★★★ |
| `offline_nmt_verify` | **14.8 GB** | **11.2.3**（含 11.3GB hf_cache、3.4GB 多档量化模型） | ★★ |
| `gpu_mt_verify` | **4.09 GB** | **11.2.2**（含 3.63GB ONNX/CT2 模型 + venv） | ★★ |
| `gpu_ocr_verify` / `ocr_verify` | 328.7 MB / 40.7 MB | RapidOCR + DirectML/OpenVINO 对照（`bench.py` / `check_dml_fallback.py` / `compare.py`） | 与 11.2.2 同族；**对 LLM 无直接贡献** |
| `localmt_verify` / `translate_verify` / `tr_test_build` / `overlay_verify` / `ovlcheck` / `app_verify` / `provider_selfcheck` / `glyph_verify` / `glyph_tests_build` / `opencv_build` | 283MB / 32MB / 3.5MB / 12.4MB / 21.7MB / 11.5MB / 2.6MB / 3.0MB / 118.9MB / 456.9MB | **`C:\AI\翻译器幻` 的构建/验证环境**（obj/.exe/harness/fuzz/build_repo/OpenCV 源码树）。`目录说明.txt` 原文："构建或验证环境；可能包含绝对路径、虚拟环境、模型或正在使用的构建产物，**未盲目搬迁**" | 无独立技术；**注意它们含大量 .obj/.exe 与 OpenCV 源码**，不是"项目" |
| `regression-ab74536` | 4.5 MB | **11.2.5**：WorkBuddy 的 git worktree | ★★ |
| `mind-v3d-doc-backup-20260927` | 0.1 MB / 4 文件 | `D:\通用智能` 的文档备份（同 `通用智能-总目标-统一路线-20260927.md` 35.6KB） | 与 `D:\通用智能` 重复 |
| `脑数据\microns-minnie65` / `飞脑研究\fafb-783` | 437.5 MB / 61.5 MB | MICrONS 小鼠皮层 / FlyWire 果蝇脑连接组**数据** | 纯数据 |
| `训练资料` / `data\roleplay_data` / `资料输出` | 52.7 MB / — / 0.03 MB | 语料、字典、图片/文档/视频/音频；`资料输出` = `arch.mmd` + `make_img.py` + `<personal-doc>.docx` | 数据 |
| `tmp`（pdfs + 7 个 py） / `Codex` / `docs` / `升级` | 10.7 MB / 空 / 空 / 空 | 临时与空目录 | 忽略 |
| `归档整理` | 5.8 MB | `搬迁清单-20260912.json` + `代码备份\_xiaomeng2_pre_workbuddy_20260908\`（3 个 py）+ 11 组 `旧运行数据\`（genesis/ledger/trust-anchor） | 备份 |
| `.codex` / `__pycache__` / `.pytest_cache`（含数十个 `.pytest-tmp-*`） | — | 工具缓存 | 忽略 |
| 顶层 **~120 个散落文件** | — | 上一轮 MiMo 预研溢出（`vulkan_*.obj`、`tmp_mimo_*`、`patch_*.py`、`lookup.spv.txt` 等） | 第一轮已判：非独立技术 |

**另有一份值得知道的记录**：`C:\AI\清理报告-20260919.json`（23.2KB，schema `zcode.disk-cleanup-manifest/v1`，2026-09-19）—— 2026-09-19 有一次针对 C:\AI 的磁盘清理，`allowed_paths` 含 `xiaomeng成品\训练资料全部`、`xiaomeng成品\模型和资源`、`千问工作\模型和资源`、`offline_nmt_verify`、`llm_endpoint_verify`、`gpu_mt_verify`、`opencv_build`、`tmp`；`policy` 原文："**只删可核实的重复/过时/中间产物；判不准一律保留；禁止区一字未动**"；并列了 `小梦2\**`、`xiaomeng成品\数字神经生长体：DN-Growth\**`、`归档\**` 的"未触碰"核查。
→ **含义**：`llm_endpoint_verify` / `gpu_mt_verify` / `offline_nmt_verify` 这三个目录**被列在允许清理范围内**。**如果要复用它们的脚本与结论，应尽快把 `scripts\` 与 `REPORT.md` 复制到 `C:\本地AI` 下**，否则下一次清理可能不再有。

### 11.4 新增失败记录（接第一轮 F1–F29）

| # | 失败/教训 | 位置 | 原文摘录 |
|---|---|---|---|
| F30 | **`-c` 会被 `-np` 整除，262K 会静默变 16K** | `llm_endpoint_verify\REPORT.md:272-282` | "`-c 4096 -np 16` 意味着**每个 slot 只有 256 token 上下文**……只剩 ~166 token 给译文" |
| F31 | **本机"端口没人监听"是超时不是拒绝；WinHTTP 超时设置对连不上的端口无效** | 同上 `:12-18` | "48 次全部 TIMEOUT……配 100/200/400/1000/1500ms，实测**都是 ~2000ms** 才返回" |
| F32 | **ORT 默认线程数会让性能对比得出错误结论** | `gpu_mt_verify\REPORT.md:413-417` | "第一次测 ONNX CPU 得到单条 402 ms……改成 `intra_op_num_threads=2` 后 7.3 ms/step（**7.4×**）" |
| F33 | **`io_binding` 救不了小 kernel 启动开销** | 同上 `:418-420` | "KV cache 留在显存几乎没变化（431.8 → 426.5 ms）" |
| F34 | **int8 不是 CT2 快的原因；量化也会掉质量** | 同上 `:421-424` | "仍比 CT2 慢 2.2×，而且译文质量肉眼可见地退化" |
| F35 | **占位符 sentinel 用了词表里没有的形状 → 输出崩坏（重复 400+ 字符）** | `offline_nmt_verify\report\REPORT.md:177-195` | "`\x01` 存活率 **0.000**……`Press Space to jump` → 点击 # # # # # # …（重复 400+ 字符）" |
| F36 | **"更高质量的量化档"可能是幻想**：int8 vs int8_float32 **30/30 句完全一致** | 同上 `:271-273` | "想靠 `int8_float32` 提升质量是**徒劳**" |
| F37 | **float32 不是"更好"，是"双向抖动"** | 同上 `:274-286` | "既不是系统性变好，也不是变坏——是**双向的**"；代价"延迟涨 3.4–3.5 倍、RSS 涨 2.8 倍、体积涨 3.9 倍" |
| F38 | **OpenCL 可用性两份报告互相矛盾**（本报告新增） | `regression-ab74536\docs\architecture\帧率优化报告.md:15` vs `技术分享\贡献件_GPU-Gabor加速器\接入说明.md:121` | "**本机无可用 OpenCL 设备**" vs "gfx1030 ……0.053 ms" |
| F39 | **启动热身期被当成稳态性能，会把健康 GPU 误判到 30Hz** | `帧率优化报告.md:75-77` | "性能治理必须跳过启动热身，再用最近窗口和 p90 服务时间作判断" |
| F40 | **每帧热路径上的 Python 循环代价是 10² ms 级** | 同上 `:65` | "1080p 单帧约 **225 ms**；旧 Harris 非极大值抑制还包含约 **87 ms** 的双重 Python 循环" |
| F41 | **DirectML 按形状缓存编译图 → 310MB 模型吃 1.1GB 显存** | `gpu_mt_verify\REPORT.md:166-171` | "对一个要和游戏抢显存的实时翻译器，这是明确的负分项" |
| F42 | **Intel iGPU 跑 LLM 比 CPU 还慢** | `gpu_mt_verify\REPORT.md:156`；`llm_endpoint_verify\REPORT.md:222` | Vulkan1 pp64 201.5 tok/s（**0.51×**）/ tg64 16.4（**0.48×**）；3B 单条 1359.7ms、批16 20034ms |

### 11.5 第一轮报告需要修正的表述

1. **第 1.2 节第 3 条**："`C:\AI` 顶层噪声极大：`.pytest_cache` 下有大量 `.pytest-tmp-*` 目录……**这些不是技术资产，本报告不计入**" —— 应改为 "顶层**散落文件**多为上一轮 MiMo 溢出；**目录**中另有 5 个含本机实测数据的独立项目（见第 11 节）"。
2. **第 6 节 E8 表格中"`C:\AI\通用智能`、`C:\AI\飞脑研究`、`C:\AI\脑数据`、`C:\AI\训练资料` → 不相关"** —— 前两者应为 "`通用智能` = 小梦早期完整原型（306.9MB/24,527 文件），判定为**具身/agent 方向，对 LLM 推理性能无直接贡献**（已看目录与 4 份设计文档标题，未逐行读）"；`脑数据` / `训练资料` 维持"纯数据"。
3. **第 7 节 / 第 9 节**：第一轮的"扫描覆盖度"里"`C:\AI`：……未读：小梦2 的 272 个 report 子目录"需补上本轮新增覆盖（llm_endpoint_verify / gpu_mt_verify / offline_nmt_verify / xiaomeng成品\实现 / regression-ab74536 / C:\AI 全目录清点）。
4. **第一轮 D5 节**引用 `翻译器幻\docs\GPU加速实测与选型.md` 的 "4.0×/1.68×" —— 现已被 `gpu_mt_verify\REPORT.md §3.5` 的 **llama-bench 原始数字（1580.6/396.8、57.8/34.4）独立交叉验证**，证据强度从"单一来源"升为"两处独立一致"。
5. **第一轮 E5 节**引用 Gabor 的 0.053ms / 0.251ms —— 现与 `帧率优化报告.md` 的"本机无可用 OpenCL 设备"**冲突**，证据强度应下调为"**存在矛盾，未验证**"。

### 11.6 本节新增的"未实测"清单

1. 本节所有数字均**抄自被扫描项目的报告**，本轮仍未运行任何模型/bench/kernel。
2. `llm_endpoint_verify` 的基准是 **2026-09-10** 用 **build 10883** 测的；我们手上的 `D:\aimx\build\llama-vulkan` 是**另一个构建**（带本地补丁的工作树）。**版本不同，数字不可直接套用。**
3. `xiaomeng成品\实现` 只读了 6 个模块的签名与 docstring；`device_runtime.py / thermal_monitor.py / persistent_gpu_visual.py / gpu_gabor_exact.py / gpu_gabor_harris.py` **未读内容**。
4. `通用智能` 的 300+ 模块、4 份设计文档，`归档`（11GB）、`小梦`（105k 文件）**未逐项核实**。
5. `regression-ab74536` 与 `WorkBuddy` 的关系已由 `.git` 文件确认（worktree），但**未确认 worktree 是否 clean**（未执行 `git status`，避免写入）。
6. 网络通道（hf-mirror.com / cdn.gh-proxy.com）是 **2026-09-10 的快照**，与当前"可直连 huggingface.co"并列存在，**未在本次复测**。
