# T4 · 低内存 + 满血 262K 执行设计（算术稿）

> 作者：lowmem（T4）｜状态：**只做设计与算术，未跑任何模型**（重型运行独占权在 T1/runner-a）
> 任务：task-4 ｜ 写入范围：本文件
> 标注约定：**【源码】**= 读了 D:\aimx\src\llama.cpp 的代码确认；**【GGUF实测】**= 用 gguf-py 直接读了本地 GGUF 的 header/张量表；**【算术】**= 由前两者推导，未跑模型；**【待实测】**= 需要 runner-a/T1 用 llama-server 实测确认。

---

## 0. 三句话结论

1. **KV 算术全部对得上**：dense 27B 每 token 64/34/18 KiB（f16/q8_0/q4_0），262144 → 16.0/8.5/4.5 GiB；35B-A3B 每 token 20/10.625/5.625 KiB，262144 → 5.0/2.656/1.406 GiB。全部由真实几何逐字节算出，与任务书给的数字一致。
2. **262144 真正的瓶颈不是 KV 显存，而是"权重放在内存里"导致的预填充时间**：dense 27B 无论怎么摆 KV，解码都被内存带宽锁在 **2.1–2.9 tok/s**，冷预填 262144 需要 **4.6–8.8 小时**。**35B-A3B 才是这台机器上唯一能实用跑满 262144 的模型**（解码上限 ~80–160 tok/s，冷预填 262144 约 7–33 分钟）。
3. **KV 可以放内存（-nkvo），不能放 SSD 做在线 KV**；但可以用 --slot-save-path + /slots/{id}?action=save|restore 把整段 KV 冷存到 SSD，把"几小时的预填充"变成"几秒的回读"。

---

## 1. 真实几何（全部 【GGUF实测】，非估算）

读法（原始命令见 §12）：PYTHONPATH=D:\aimx\src\llama.cpp\gguf-py + gguf.GGUFReader，只读 header 与张量表。

### 1.1 dense 27B — C:\本地AI\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf

| 键 | 值 |
|---|---|
| general.architecture | qwen35 |
| qwen35.block_count | **64** |
| qwen35.context_length | **262144** |
| qwen35.embedding_length | 5120 |
| qwen35.feed_forward_length | 17408 |
| qwen35.attention.head_count | 24 |
| qwen35.attention.**head_count_kv** | **4** |
| qwen35.attention.**key_length / value_length** | **256 / 256** |
| qwen35.**full_attention_interval** | **4** |
| qwen35.ssm.*（gated delta net） | conv_kernel 4, state_size 128, group_count 16, time_step_rank 48, inner_size 6144 |
| 词表 | 248320 |
| nextn / MTP 张量 | **无**（无任何 nextn 张量）→ 不能用 --spec-type draft-mtp |
| 张量总数 / 张量总字节 | 851 / 23,571,388,416 B = **21.953 GiB**（文件 23,582,382,688 B） |
| 量化 | Q6_K 497 个、F32 353 个、BF16 1 个（output.weight） |

**层结构（【源码】src/models/qwen35.cpp:17-23 + 【GGUF实测】张量）**：is_recr(i) = ((i+1) % 4 != 0) →
**16 个全注意力层**（0-based idx 3,7,11,…,63）+ **48 个线性注意力层**。验证：blk.3 有 attn_k.weight [5120,1024]、attn_v.weight [5120,1024]；blk.0 有 attn_qkv [5120,10240]、ssm_conv1d [4,10240]。
→ n_embd_k_gqa = 4 heads × 256 = 1024，n_embd_v_gqa = 1024。

### 1.2 35B-A3B — C:\本地AI\nex35b\Qwen3.8-35B-A3B-Distill.APEX-I-MiniPlus-V2.1-Abliterated.gguf（14,658,690,144 B，已下完）

| 键 | 值 |
|---|---|
| general.architecture | qwen35moe |
| qwen35moe.block_count | **40**（**不含** MTP 块） |
| qwen35moe.context_length | **262144** |
| qwen35moe.embedding_length | 2048 |
| qwen35moe.attention.head_count | 16 |
| qwen35moe.attention.**head_count_kv** | **2** |
| qwen35moe.attention.**key_length / value_length** | **256 / 256** |
| qwen35moe.**full_attention_interval** | **4**（attention.recurrent_layers = T,T,T,F,… 实测数组） |
| qwen35moe.expert_count / expert_used_count | **256 / 8** |
| qwen35moe.expert_feed_forward_length / …_shared_… | **512 / 512** |
| qwen35moe.ssm.* | conv_kernel 4, state_size 128, group_count 16, time_step_rank **32**, inner_size **4096** |
| 张量总数 / 张量总字节 | 733 / 14,647,700,992 B = **13.642 GiB** |
| 量化 | experts 为 Q3_K + IQ3_XXS，token_embd Q3_K，output.weight Q6_K，attn Q3_K/Q6_K |

→ **10 个全注意力层 + 30 个线性注意力层**（40/4 = 10，与任务书一致）。
→ n_embd_k_gqa = 2 heads × 256 = 512。

MTP 头在同目录另一个文件里（**独立 draft，必须 -md 传入**）：
mtp-Qwen3.8-35B-A3B-Distill-Q8_0.gguf（1,990,650,112 B，nextn_predict_layers=1，含 blk.40.* 23 个张量 + 自己的 token_embd/output）与 …_Q4_0.gguf（1,191,151,872 B）。

---

## 2. KV / 循环态算术（**【算术】**，公式 + 逐字节结果）

### 2.1 每 token KV 公式

    每 token KV 字节 = n_full_layers × n_kv_head × (head_k + head_v) × bytes_per_element
      f16 = 2 B/元素 ; q8_0 = 34/32 = 1.0625 B/元素 ; q4_0 = 18/32 = 0.5625 B/元素 ; f32 = 4 B/元素

| 模型 | 元素数(K+V)/token | f16 | q8_0 | q4_0 | q8_0-K + q4_0-V |
|---|---|---|---|---|---|
| dense 27B（16 层 × 4 head × 512） | 32 768 | 64.00 KiB | 34.00 KiB | 18.00 KiB | 26.00 KiB |
| 35B-A3B（10 层 × 2 head × 512） | 10 240 | 20.00 KiB | 10.625 KiB | 5.625 KiB | 8.125 KiB |

### 2.2 满 262144 上下文

| 模型 | f16 | q8_0 | q4_0 | q8K+q4V | （参考）f32 |
|---|---|---|---|---|---|
| dense 27B | **16.00 GiB** | **8.50 GiB** | **4.50 GiB** | 6.50 GiB | 32.00 GiB |
| 35B-A3B | **5.00 GiB**【**实测 = 算术一致**：runner-a 日志 `size = 5120.00 MiB, K (f16) 2560, V (f16) 2560`】 | **2.656 GiB**【算术，待实测】 | **1.406 GiB**【算术，待实测】 | 2.031 GiB【算术】 | 10.00 GiB【算术】 |

（dense 16×65536×262144 = 17 179 869 184 B；35B 10×20480×262144 = 5 368 709 120 B。与任务书给定值完全一致。）

### 2.3 线性注意力的循环态（**常被漏算，且与 -ctk/-ctv 无关**）

**【源码】** src/llama-model.cpp:2625-2626, 2678-2679 把循环态类型**硬编码为 GGML_TYPE_F32**，-ctk/-ctv/-ctkd/-ctvd **不会**改变它。

    n_embd_r = (ssm_conv_kernel - 1) × (ssm_inner + 2 × ssm_group × ssm_state)   // 卷积态
    n_embd_s = ssm_state × ssm_inner                                            // delta-net 状态
    每层字节 = (n_embd_r + n_embd_s) × 4 B ；总量 = × 递归层数 × (1 + n_rs_seq) 行

| 模型 | n_embd_r | n_embd_s | 每层 | 递归层数 | 每序列总量 | n_rs_seq=3 时（4 行） |
|---|---|---|---|---|---|---|
| dense 27B | 30 720 | 786 432 | 3.117 MiB | 48 | **149.6 MiB** | 598.5 MiB |
| 35B-A3B | 24 576 | 524 288 | 2.094 MiB | 30 | **62.8 MiB** | 251.3 MiB |

**【源码】** 行数 = mem_size × (1 + n_rs_seq)（llama-memory-recurrent.cpp:101），mem_size = max(1, n_seq_max)。

### 2.4 可选 KV 类型（**【源码】** common/arg.cpp:300-331）

f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1。
**【源码】** src/llama-context.cpp:464-466：**V 用量化类型必须开 Flash Attention**，否则直接抛
quantized V cache was requested, but this requires Flash Attention。
→ 任何 -ctv q8_0/q4_0/… 的配置**必须** -fa on。dense 27B 不是 MLA，K/V 可以用不同类型（只有 MLA/DeepSeek4 禁止 K≠V，见 llama-context.cpp:3788）。

---

## 3. 权重字节账（**【GGUF实测】**，用于挑 -ngl / --n-cpu-moe）

### 3.1 dense 27B（无专家 → --n-cpu-moe **无效**，要用 --n-cpu-ffn）

| 项 | 字节 |
|---|---|
| 非层张量 | 3419.6 MiB = 3.34 GiB（其中 output.weight BF16 2425.0 MiB、token_embd Q6_K 994.6 MiB） |
| 全注意力层 | 16 × 291.252 MiB = 4.55 GiB（FFN 209.182 + attn_q 49.219 + attn_output 24.609 + k/v 各 4.102 + norm） |
| 线性注意力层 | 48 × 299.995 MiB = 14.06 GiB（FFN 209.182 + qkv 41.016 + gate 24.609 + ssm_out 24.609 + ssm 小张量 0.53） |
| 合计 | 22 479.4 MiB = **21.953 GiB**（Q6_K 0.8203 B/param → ≈27.4 B 参数） |

累计 -ngl（MiB）：8→2382  16→4765  24→7147  26→7747  28→8339  32→9530  42→12212  56→16677  64→19060（64 = 全部层，还要再加非层 3420）

### 3.2 35B-A3B（MoE，专家占 89.3%）

| 项 | 字节 |
|---|---|
| 专家（ffn_{up,down,gate}_exps） | **12 480.0 MiB = 12.188 GiB（89.3%）** |
| 共享专家 _shexp | 82.8 MiB |
| 路由 ffn_gate_inp | 80.0 MiB |
| 其余注意力/线性注意力/norm | 720.1 MiB |
| 非层（embd/output/norm） | 606.3 MiB |
| 合计 | 13 969.1 MiB = **13.642 GiB** |

累计 -ngl（MiB）：8→2817  16→5417  24→7946  30→9845  33→10900  36→11955  40→13363

---

## 4. 预算表（**【算术】**，假设 显存 512 GB/s、内存 45 GB/s、SSD 3.5 GB/s）

**设计预算**：可用 VRAM = 16 GiB 卡 − 桌面 2.6 GiB = **13.4 GiB**，再留 **1.0 GiB** 给计算图/碎片 → 可分配 12.4 GiB。
RAM：30.8 GB 总（当前可用 ~23 GB）→ 设计上限 **20 GiB**（留 4–8 GiB 给系统与浏览器）。

解码时间模型（每生成 1 token 必须把"激活权重 + 全部 KV"从各自介质读一遍）：

    t = (显存字节)/512GB/s + (内存字节)/45GB/s

MoE 只读**被路由到的 8/256 专家**：batch=1 时每 token 激活专家读量 = 12 480 × 8/256 = **390 MiB**（非专家 1489 MiB 每 token 全读；output.weight 397.9 MiB 每 token 读；token_embd 只读行，可忽略）。

### 4.1 dense 27B @ 262144

| KV 类型 | KV 位置 | -ngl | GPU 权重 | RAM 权重+KV | ms/token | tok/s（**算术上限**） |
|---|---|---|---|---|---|---|
| q4_0 (4.5 GiB+0.15) | 显存 | 26 | 7.57 GiB | 14.39 GiB | 369 | **2.71** |
| q4_0 | **内存 -nkvo** | 42 | 12.22 GiB | 14.38 GiB | 369 | **2.71** |
| q8_0 (8.5 GiB+0.15) | 显存 | 12 | 3.49 GiB | 18.46 GiB | 466 | **2.15** |
| q8_0 | 内存 -nkvo | 42 | 12.22 GiB | 18.38 GiB | 464 | **2.15** |
| f16 (16.0 GiB) | 显存 | — | — | — | — | **不可行**（KV 16.15 > 12.4 GiB） |
| f16 | 内存 -nkvo | 42 | 12.22 GiB | **25.88 GiB** | 643 | 1.55（**超 RAM 预算**） |

**这张表最重要的两个结论**：
- KV 放显存还是放内存，**解码速度几乎一样**（q4_0：2.71 vs 2.71；q8_0：2.15 vs 2.15）。因为把 KV 从显存挪到内存，腾出的显存刚好能多放等量的权重，两者带宽代价接近（4.83 GB 走 45 GB/s ≈ 107 ms，而 4.99 GB 权重从内存搬到显存省 ≈ 101 ms）。**KV 位置对 dense 27B 不是速度杠杆**；但**放显存更好**：省 RAM，且预填充阶段的 attention 不占内存带宽。
- **16 GiB 显存 + 22 GiB 稠密模型 = 解码硬顶 ~3 tok/s**，与上下文长度关系不大（空上下文也只有 3.88 tok/s @ -ngl 42）。

### 4.2 35B-A3B @ 262144（-ngl 99 + --n-cpu-moe N，KV 位置可自由选）

每 token 固定读：非专家 1679 MiB + 激活专家（按放置位置分配到 512 或 45 GB/s）。

| --n-cpu-moe | 显存占用（权重+KV q8_0 2.72+RS 0.06）+1.0 保留 | 每 token GPU读 / CPU读 | 带宽 ms | CPU 算力 ms | 上限 tok/s（算术） | 262144 冷预填（全核 / -t 4） |
|---|---|---|---|---|---|---|
| 0 | 16.36+1.0 ✗超显存 | 2069 / 0 MiB | 4.2 | 0.0 | 236 | ~0 / 0 分钟 |
| 5 | 14.84+1.0 ✗ | 2020 / 49 | 5.3 | 0.6 | 190 | 2.7 / 4.1 分钟 |
| 10 | 13.31+1.0 ✗（差 0.9） | 1971 / 98 | 6.3 | 1.3 | 159 | 5.5 / 8.2 分钟 |
| **13** | **12.40+1.0 ✓** | 1942 / 127 | 6.9 | 1.6 | **144** | **7.1 / 10.7 分钟** |
| 16 | 11.48+1.0 ✓ | 1913 / 156 | 7.6 | 2.0 | 132 | 8.8 / 13.2 分钟 |
| 21 | 9.96+1.0 ✓ | 1864 / 205 | 8.6 | 2.6 | 116 | 11.5 / 17.3 分钟 |
| 30 | 7.22+1.0 ✓ | 1776 / 293 | 10.5 | 3.8 | 96 | 16.5 / 24.7 分钟 |
| **40**（专家全在内存） | **4.17+1.0 ✓✓** | 1679 / 390 | 12.5 | 5.0 | **80** | 22.0 / 33.0 分钟 |

**--n-cpu-moe 40 的额外好处**：显存只占 4.17 GiB（KV q8_0），换成 **f16 KV（5.0 GiB）总占用也只有 6.5 GiB** → **262144 满上下文 + 零 KV 量化损失**，仍然有 ~80 tok/s 的算术上限。这是"低内存 + 满血 262K + 保质量"三者兼得的组合。

### 4.3 其它 KV 类型下的 35B-A3B 权重预算（-ngl 99）

| KV | KV+RS | 权重预算（12.4 GiB − KV） | 对应最大 --n-cpu-moe |
|---|---|---|---|
| q4_0 | 1.47 GiB | 10.93 GiB | ≈10 |
| q8_0 | 2.72 GiB | 9.68 GiB | ≈13 |
| f16 | 5.06 GiB | 7.34 GiB | ≈21（或 40 + 把省下的显存留给别的） |

---

## 5. 速度上限（第二部分）：**预填充才是 262K 的死穴**

解码是带宽问题，**预填充是算力问题**，而且 CPU 侧是小核：

    预填充 rate ≈ min( GPU有效算力 / (2×GPU参数量) , CPU有效算力 / (2×CPU参数量) )
    假设 GPU(Vulkan, RDNA2, fp16) ≈ 20 TFLOPS；CPU(i5-13600K, AVX2, Q6_K vec_dot) ≈ 300–500 GFLOP/s

### 5.1 dense 27B（CPU 侧是瓶颈）

| -ngl | GPU 参数 / 速率 | CPU 参数 / 速率 | 合成 tok/s | 262144 | 32768 | 8192 |
|---|---|---|---|---|---|---|
| 12 | 4.6 B / ~2200 | 24.2 B | 8.3 | **528 分钟** | 66 分钟 | 16.5 分钟 |
| 26 | 9.9 B / ~1000 | 18.8 B | 10.6 | 411 分钟 | 51 分钟 | 12.9 分钟 |
| 42 | 16.0 B / ~630 | 12.7 B | 15.7 | 278 分钟 | 35 分钟 | 8.7 分钟 |
| 56 | 21.3 B / ~470 | 7.4 B | 27.0 | 162 分钟 | 20 分钟 | 5.1 分钟 |
| 64（不可达） | 28.7 B | 0 | 348 | 13 分钟 | 1.6 分钟 | — |

**即使 -ngl 56（VRAM 16.29 GiB，物理上装不下），冷预填 262144 也要 2.7 小时。**
再乘 -t 4 的资源纪律系数（≈×1.5）→ **dense 27B 的 262144 冷预填 = 4–9 小时**。

### 5.2 35B-A3B（MoE，激活参数 ≈1.0 B 专家 + 0.13 B 共享 + 注意力/头 ≈0.8 B）

见 §4.2 最后一列：**262144 冷预填 7–33 分钟**，比 dense 快 10–40 倍。

> ⚠️ 这条算术直接改变设计结论：**"满血 262144"要用 35B-A3B，不要用 dense 27B。**
> 若必须用 dense 27B，请把工作上下文压到 8K–32K（见 §7.2 记忆网关）。

---

## 6. 核实（一）：llama.cpp 到底支不支持 KV 放内存 / SSD

### 6.1 放内存 → **支持** 【源码】

| 环节 | 位置 | 事实 |
|---|---|---|
| 参数 | common/arg.cpp:2410-2417 | -kvo/--kv-offload（默认开）与 -nkvo/--no-kv-offload，env LLAMA_ARG_KV_OFFLOAD |
| 传递 | common/common.cpp:1698 | cparams.offload_kqv = !params.no_kv_offload（**与 -ngl 无关**：即使只 offload 一部分层，KV 照样整体上卡；反之 -nkvo 就是整体下内存） |
| 生效 | src/llama-model.cpp:2683, 2723 | cparams.offload_kqv 同时传给 llama_kv_cache（注意力 KV）**和** llama_memory_recurrent（线性注意力循环态） |

→ -nkvo 会把**注意力 KV + 循环态**一起放主机内存。qwen35/qwen35moe 是 hybrid 架构（llama_memory_hybrid，src/llama-memory-hybrid.cpp:34-65），两部分共用一个 offload 开关。

### 6.2 放 SSD → **不支持做在线 KV**【源码】

全仓库**没有**任何让 attention 直接读磁盘的 backend，也没有 KV 分页/换出参数（arg.cpp 里所有含 cache 的参数只有 --cache-idle-slots / --prompt-cache* / --cache-prompt / --cache-reuse / --cache-ram）。能做到的只有"冷存/回读"：

| 机制 | 参数/接口 | 介质 | 大小/备注 |
|---|---|---|---|
| slot 状态落盘 | --slot-save-path DIR（arg.cpp:3609-3622）+ POST /slots/{id}?action=save\|restore（server README:1148-1185） | **SSD** | 手工触发，整段序列状态（KV+循环态） |
| RAM prompt cache | -cram/--cache-ram N（默认 8192 MiB，-1 无限，0 关，arg.cpp:1713-1717）+ --cache-idle-slots（默认开，arg.cpp:1729） | **内存** | server_prompt_cache（server-task.cpp:1711/1793/1870）：limit_size = N MiB，limit_tokens = n_ctx；单条超过 limit 直接跳过 |
| CLI 会话缓存 | --prompt-cache FILE / --prompt-cache-all / --prompt-cache-ro（arg.cpp:1864-1878） | 文件 | 仅 llama-cli |
| lookup 表（**不是 KV**） | -lcs/-lcd --lookup-cache-static/dynamic FNAME（README:162-163） | 文件 | n-gram 查表 |

**算术**：dense 27B q4_0 KV 4.5 GiB + RS 0.15 GiB → SSD@3.5 GB/s ≈ **1.4 s** 读回（未计序列化与 PCIe 上传，**【待实测】**）；对比重新预填 262144 要 4.6–8.8 小时 → **落盘/回读是 262K 场景下收益最大的单项优化**。

---

## 7. 前缀预热 · 记忆网关 · 推测解码

### 7.1 前缀预热 / 上下文复用

| 机制 | 默认 | 作用 | 对 262K 的意义 |
|---|---|---|---|
| --cache-prompt（arg.cpp:3570） | **开** | 复用上一请求的公共前缀，只处理后缀 | **必须保持开着** |
| --cache-reuse N（arg.cpp:3578） | 0（关） | 允许在中间分叉时用 KV shifting 复用最小 N token 的块 | 多轮对话/长 system prompt 场景建议设 **256** |
| -sps/--slot-prompt-similarity（README:242） | 0.10 | 请求与 slot 的相似度门限 | 长上下文建议提到 0.3–0.5，避免误配 |
| -cram/--cache-ram + --cache-idle-slots | 8192 MiB / 开 | 空闲 slot 的**完整状态**存内存、清 slot | 单条状态大小 = KV + RS：dense@q4_0 = **4.65 GiB**、dense@f16 = **16.15 GiB**（后者 > 默认 8 GiB 上限，会被跳过）。262K 场景建议 -cram 2048（只留短前缀）或按需调大 |
| -ctxcp/--ctx-checkpoints + -cms/--checkpoint-min-step（arg.cpp:1695-1709） | **32** / 8192 | **hybrid/循环模型专用**：循环态不能部分回滚，必须按 checkpoint 存 | **代价极大且常被忽略**：每个 checkpoint = 仅循环态（LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY，server-context.cpp:2363）→ dense **149.6 MiB/个**、35B **62.8 MiB/个**。默认 32 个 = **4.68 GiB / 1.96 GiB（每 slot！）**。**建议 -ctxcp 4（0.58/0.25 GiB）或 8** |

### 7.2 记忆网关（控上下文）

**为什么必须做**：冷预填成本（§5）dense 每 1K token ≈ 94 s（-t 4 ≈141 s），35B-A3B 每 1K ≈ 1.4 s。
**做法**：把 live context 控制在 8K–32K，其余走检索/摘要/外置记忆；KV 常驻不重建。
**RAM 成本（算术）**：每 1K token 的 prompt-cache 状态 = 62.5 MiB(f16) / 33.2 MiB(q8_0) / 17.6 MiB(q4_0)，外加**固定**循环态 149.6 MiB（dense）/ 62.8 MiB（35B）。
→ 16K live ctx @q8_0 ≈ 0.53 GiB + 0.15 GiB ≈ **0.68 GiB/条**（对比 262144 全量 = 8.65 GiB）。

### 7.3 n-gram 推测解码 --spec-type ngram-mod

**【源码】** 支持的 spec 类型（common/speculative.cpp:33-45）：
none, draft-simple, draft-eagle3, draft-mtp, draft-dflash, draft-dspark, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache；--spec-default = 自动开 ngram-mod。

**成本**
- 权重侧：0（不起第二个模型）。内存 **~16 MiB**（docs/speculative.md:172 "Lightweight (~16 MB)"）。
- n_rs_seq：**0**。**【源码】** common/common.h:395-401 只有 draft-mtp / eagle3 / dflash / dspark 才 n_rs_seq = draft.n_max，ngram-* 不增加循环态行数 → **对 hybrid 模型无额外状态开销**，这是它相对 MTP 的最大优势。
- CPU 开销：文档样例 dur(b,g,a) = 0.149, 0.347, 0.005 ms（生成 0.347 ms/次）。
- 参数：--spec-ngram-mod-n-match(24) / -n-min(48) / -n-max(64)。文档明确写：**"small n are not recommended；MoEs require long drafts；dense models: can reduce n-min and n-max"**。

**收益（算术）**
- dense 27B 是**权重带宽瓶颈**（每 token 必须把 22 GiB 过一遍，≈360 ms）。ngram-mod 若一次接受 k 个 token，则这 360 ms 被 k 个 token 摊掉 → 理论上限 ≈ **k 倍**。文档样例接受率 0.703（90/128）→ 实际倍率 ≈1.5–2.5×（取决于文本重复度）。
- 35B-A3B 的瓶颈在 CPU 专家算力（每 token ≈1.3–5.0 ms，见 §4.2），验证批的 CPU 算力随 token 数线性增长 → 收益远小于 dense，**只有接受率很高（重复代码/推理复读）时才明显**。
- 代价：接受率低时只亏一个验证批的批处理开销（dense 约 +5–15%）。

### 7.4 MTP 推测解码 --spec-type draft-mtp（35B-A3B 专属）

**【源码】** common/speculative.cpp:2642：draft-mtp **必须有 draft context**（params.draft.ctx_dft != nullptr）→ 必须 -md。
主 GGUF block_count=40（无 nextn 张量）→ **必须传 MTP 文件**。

| 项 | 算术 |
|---|---|
| draft 权重 | Q8_0 **1.99 GB** / Q4_0 **1.19 GB**（独立加载，--spec-draft-ngl 控制上卡；放内存时每 token 要多读 1 GB → ~24 ms，**不建议**，要么上卡要么别用） |
| target 循环态 | **× (1 + n_max)**（n_rs_seq = draft.n_max，默认 3 → 4 行）：62.8 → **251 MiB**；dense 若可用则是 149.6 → 599 MiB |
| draft KV | **【源码】** draft ctx 的 n_ctx = target n_ctx（speculative.cpp:2548），且只给 nextn 层建普通 KV（llama-model.cpp:2752-2753, 2812-2828）→ 262144 × 2 KiB = **512 MiB (f16)**，可用 --spec-draft-type-k/v q8_0 压到 **136 MiB** |
| 收益 | MTP 是"模型自带草稿头"，接受率通常高于 ngram；但每步要多跑一层（1.19–1.99 GB 权重） |

**推荐顺序**：先 ngram-mod（零风险、零权重），MTP 作为可选加速项，**【待实测】**对比接受率与端到端 tok/s。

---

## 8. 两套可直接照抄的命令行

> 通用：D:\aimx\build\llama-vulkan\bin\Release\llama-server.exe；Windows 用 ^ 续行（cmd）或反引号（pwsh）。
> 所有参数名均已对照 common/arg.cpp 与 server README 校验存在。
> **先读 §9 红线**：不要同时跑两套；两套都是"一个重型进程"。

### 8.1 推荐主配置：**35B-A3B + 满血 262144 + q8_0 KV + --n-cpu-moe 13**（速度优先）

    D:\aimx\build\llama-vulkan\bin\Release\llama-server.exe ^
      -m  "C:\本地AI\nex35b\Qwen3.8-35B-A3B-Distill.APEX-I-MiniPlus-V2.1-Abliterated.gguf" ^
      --alias qwen38-35b-a3b ^
      -c 262144 ^
      -np 1 -kvu ^
      -fa on ^
      -ctk q8_0 -ctv q8_0 ^
      -ngl 99 --n-cpu-moe 13 ^
      -t 4 -tb 4 ^
      --cache-prompt --cache-reuse 256 -sps 0.3 ^
      --cache-ram 2048 --cache-idle-slots ^
      -ctxcp 8 -cms 32768 ^
      --slot-save-path "C:\本地AI\nex35b\slots" ^
      --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 ^
      --host 127.0.0.1 --port 8080

- **算术预期**：显存 ≈ 12.40 GiB 权重 + 2.72 GiB KV/RS + ~1 GiB 计算图 ≈ **13.4 GiB（贴着上限，建议先降到 --n-cpu-moe 16 试）**；内存 ≈ 专家 4.1 GiB（mmap 页缓存）+ 检查点 0.5 GiB；解码上限 **~144 tok/s**；冷预填 262144 **≈7–11 分钟**。
- **【待实测】**：显存实际峰值（Vulkan 计算缓冲）、-fa on 在 Vulkan 上的实际吞吐、预填充 tok/s、ngram-mod 接受率。

### 8.2 低显存安全版：**35B-A3B + 满血 262144 + f16 KV + 专家全在内存**

    D:\aimx\build\llama-vulkan\bin\Release\llama-server.exe ^
      -m  "C:\本地AI\nex35b\Qwen3.8-35B-A3B-Distill.APEX-I-MiniPlus-V2.1-Abliterated.gguf" ^
      --alias qwen38-35b-a3b-safe ^
      -c 262144 ^
      -np 1 -kvu ^
      -fa on ^
      -ctk f16 -ctv f16 ^
      -ngl 99 --n-cpu-moe 40 ^
      -t 4 -tb 4 ^
      --cache-prompt --cache-reuse 256 -sps 0.3 ^
      --cache-ram 2048 --cache-idle-slots ^
      -ctxcp 4 -cms 32768 ^
      --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 ^
      --host 127.0.0.1 --port 8080

- **算术预期**：显存 ≈ 1.45 GiB(非专家权重) + 5.06 GiB(f16 KV+RS) + ~1 GiB ≈ **7.5 GiB（余量充足，可同时开桌面/浏览器）**；内存 ≈ 专家 12.19 GiB + 页缓存；解码上限 **~80 tok/s**；冷预填 262144 **≈22–33 分钟**（-t 4）。
- 优点：**KV 零量化**、显存一半空闲、可再挂 MTP（-md mtp-…Q4_0.gguf --spec-type draft-mtp --spec-draft-ngl 99 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 --spec-draft-n-max 3，加 ~1.2 GiB 显存 + 251 MiB 循环态）。
- **【待实测】**同上。

### 8.3 dense 27B 的 262144 版本（**不推荐，仅作对照，别当主力**）

    D:\aimx\build\llama-vulkan\bin\Release\llama-server.exe ^
      -m  "C:\本地AI\Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-Q6_K.gguf" ^
      -c 262144 -np 1 -kvu -fa on ^
      -ctk q8_0 -ctv q8_0 -nkvo ^
      -ngl 42 -t 4 -tb 4 ^
      --cache-prompt --cache-reuse 256 ^
      --cache-ram 1024 -ctxcp 4 -cms 32768 ^
      --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 16 --spec-ngram-mod-n-max 32 ^
      --host 127.0.0.1 --port 8080

- **算术预期**：显存 12.22 GiB 权重 + ~1 GiB 计算图；内存 9.73 GiB 权重 + 8.50 GiB KV + 0.15 GiB 循环态 + 0.58 GiB 检查点 ≈ **19.0 GiB（很紧）**；**解码 ~2.15 tok/s，冷预填 262144 ≈ 4.6–6.9 小时**。
- 想要更快就砍上下文：-c 32768 → 预填 ≈35–52 分钟；-c 8192 → ≈9–13 分钟。或者换 §8.1/8.2。

> 备注：dense 27B 想省显存可以用 --n-cpu-ffn N（每层 FFN 209.18 MiB，dense 模型类比 --n-cpu-moe），但**它不改变 §4.1 的结论**（任何摆法都是 ~2–3 tok/s），因此没有进推荐配置。

---

## 9. 红线与资源纪律（写进执行手册）

1. §8 两套配置**互斥**，任何时刻只跑一个重型进程；跑之前确认显存剩余 ≥ 13.4 GiB。
2. -t 4 -tb 4 已写进命令；预填充会更慢（§5 的"全核"数字 × 1.5），这是刻意的安全余量。
3. **可用内存 < 2 GiB 立即停**。最危险的是 dense 27B + f16 KV + -nkvo = 25.88 GiB（§4.1 最后一行，**不要跑**）。
4. --slot-save-path 目录必须先建好（arg.cpp:3614 会校验目录存在，否则启动即报 not a directory）。

---

## 10. 待实测清单（交给 runner-a / T1，一次只跑一项）

| # | 测什么 | 怎么测 | 预期（算术值，用于对账） |
|---|---|---|---|
| 1 | 35B-A3B 启动日志里的 KV/RS 实际占用 | llama-server 日志里搜 KV self size / RS buffer size / n_ctx | KV q8_0 ≈ 2720 MiB、RS ≈ 62.8 MiB；dense 27B：q8_0 8704 MiB / RS 149.6 MiB |
| 2 | 满 262144 能否加载不 OOM | 从 -ngl 99 --n-cpu-moe 21 起，逐步降到 13 | 显存峰值（§4.2 最后两列） |
| 3 | 冷预填 262144 实际耗时 | --metrics 看 prompt_tokens_seconds；先用 -c 8192 外推 | 35B：≈1.4 ms/token 量级；dense：按 §5.1 × 1.5 |
| 4 | 解码 tok/s @ ctx=0 / 32K / 262K | timings_per_token | §4.1、§4.2 的 tok/s 列 |
| 5 | ngram-mod 接受率与净收益 | 同一 prompt 开/关 --spec-type ngram-mod，看 draft acceptance rate 与总耗时 | dense 1.5–2.5×；35B 1.1–1.7× |
| 6 | -ctxcp 内存占用 | 对比 -ctxcp 32 vs 4 的 RSS | 每 checkpoint 149.6/62.8 MiB |
| 7 | slot save/restore 时延 | POST /slots/0?action=save → restore_ms | 4.5 GiB@3.5 GB/s ≈ 1.4 s |
| 8 | MTP draft 收益 | -md mtp-…Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 | 接受率与 tok/s 增量 |
| 9 | -fa on 是否真的生效 | 日志 flash_attn = enabled + 量化 V 不报错 | -ctv q8_0 无 FA 会直接抛错（源码事实） |

---

## 11. 一页速查

| 问题 | 答案 |
|---|---|
| dense 27B KV/token | 64 KiB(f16) / 34 KiB(q8_0) / 18 KiB(q4_0) 【算术】 |
| 35B-A3B KV/token | 20 KiB / 10.625 KiB / 5.625 KiB 【算术】 |
| 262144 KV 总量 | dense 16.0/8.5/4.5 GiB；35B 5.0/2.656/1.406 GiB 【算术】 |
| 循环态（不随上下文变） | dense 149.6 MiB/序列；35B 62.8 MiB/序列；**F32 硬编码，-ctk/-ctv 无效** 【源码】 |
| KV 放内存 | ✅ -nkvo（KV + 循环态一起下内存）【源码】 |
| KV 放 SSD | ❌ 无在线 KV；只有 --slot-save-path 冷存/回读 + --cache-ram 内存缓存【源码】 |
| 量化 V | 必须 -fa on【源码】 |
| spec 类型 | none / draft-simple / draft-eagle3 / draft-mtp / draft-dflash / draft-dspark / ngram-simple / ngram-map-k / ngram-map-k4v / ngram-mod / ngram-cache 【源码】 |
| 谁会让循环态 ×(1+n_max) | **只有** draft-mtp / eagle3 / dflash / dspark；ngram-* 不会【源码】 |
| 262K 的真正瓶颈 | **预填充**（dense 4.6–8.8 h；35B 7–33 min），不是 KV 显存 |
| 最佳组合 | **35B-A3B + -ngl 99 --n-cpu-moe 13..40 + 262144 + -fa on**（§8.1/8.2） |

---

## 12. 原始命令与原始数字（可复现）

**读 GGUF 元数据/张量表**（只读，不加载模型、不占资源）：

    $env:PYTHONIOENCODING='utf-8'
    $code = @'
    import sys; sys.path.insert(0, r"D:\aimx\src\llama.cpp\gguf-py")
    from gguf import GGUFReader
    r = GGUFReader(r"C:\本地AI\nex35b\Qwen3.8-35B-A3B-Distill.APEX-I-MiniPlus-V2.1-Abliterated.gguf")
    for k,f in r.fields.items(): print(k, f.contents())
    '@
    $code | & "C:\Users\<user>\AppData\Local\Programs\Python\Python310\python.exe" -

**关键源码位置**（全部只读）：

| 事实 | 文件:行 |
|---|---|
| spec 类型表 | common/speculative.cpp:33-45 |
| n_rs_seq 只由 MTP/eagle3/dflash/dspark 触发 | common/common.h:395-401 |
| n_rs_seq 传入上下文 | common/common.cpp:1676 |
| KV 类型白名单 | common/arg.cpp:300-331 |
| -nkvo / -kvo | common/arg.cpp:2410-2417 |
| -ctk/-ctv | common/arg.cpp:2433-2458 |
| -cmoe/--n-cpu-moe/--n-cpu-ffn | common/arg.cpp:2755-2782 |
| 专家/稠密 FFN 正则 | common/common.h:1148-1150 |
| -cram/--cache-ram、--cache-idle-slots | common/arg.cpp:1713-1735 |
| -ctxcp、-cms 默认 32 / 8192 | common/arg.cpp:1695-1709、common/common.h:630-632 |
| --cache-prompt / --cache-reuse | common/arg.cpp:3570-3586 |
| --slot-save-path（校验目录） | common/arg.cpp:3609-3622 |
| offload_kqv = !no_kv_offload | common/common.cpp:1698 |
| 循环态类型硬编码 F32 + offload 标志 | src/llama-model.cpp:2622-2631, 2678-2684, 2718-2724 |
| 循环态尺寸公式 | src/llama-hparams.cpp:208-258 |
| 量化 V 需要 FA | src/llama-context.cpp:464-466 |
| n_ctx 按 256 对齐、n_ctx_seq 规则 | src/llama-context.cpp:289-305 |
| checkpoint 只存循环态（PARTIAL_ONLY） | tools/server/server-context.cpp:2363、src/llama-memory-hybrid.cpp:190-195 |
| prompt cache 大小/淘汰 | tools/server/server-task.cpp:1711-1791, 1870-1901 |
| MTP 需要 draft ctx + 只给 nextn 层建 KV | common/speculative.cpp:2642, 2548、src/llama-model.cpp:2752-2753, 2812-2828 |
| qwen35/qwen35moe is_recr 规则（interval=4） | src/models/qwen35.cpp:17-23、src/models/qwen35moe.cpp:20-26 |

**原始数字（本报告直接引用）**：
- dense 27B 张量总字节 23571388416；非层 3585769155（output BF16 2542796800 + token_embd Q6_K 1042951875 + norm 20480）
- 35B-A3B 张量总字节 14647700992；专家 13085798400（=12 480.0 MiB）；非层 635811840（=606.3 MiB）
- 容量假设：显存可用 13.4 GiB、保留 1.0 GiB、内存设计上限 20 GiB
- 带宽假设：显存 512 GB/s、内存 45 GB/s、SSD 3.5 GB/s
- 算力假设：GPU(Vulkan) 20 TFLOPS、CPU(AVX2, Q6_K) 300–500 GFLOP/s

---

*本文件全部结论分三类：源码事实 / GGUF 实测 / 算术推导，均在上文逐条标注；未跑任何模型，所有速度数字都是**带宽-算力上限**，实测值只会更低。*
---

# 追加部分（runner-a 实测回来后修订）【实测，来自 T1 runner-a】+【算术】

> 本追加不删改前文任何数字。第 13 节是对账与更正说明，第 14–16 节是新模型与新预测表。

## 13. 对账与更正说明

### 13.1 KV：f16 预测与实测**逐字节一致**；2720 MiB 是 q8_0 的预测值，不是 f16 的错算

实测日志：`llama_kv_cache: size = 5120.00 MiB (262144 cells, 10 layers, 1/1 seqs), K (f16) 2560 MiB, V (f16) 2560 MiB`

逐字节推导（35B-A3B，10 个全注意力层）：
- K 元素数/token = 10 层 × 2 KV head × 256 head_dim = **5 120**；× 262144 = **1 342 177 280 元素**
- **f16**：1 342 177 280 × 2 B = 2 684 354 560 B = **2560 MiB（K）**；V 同 → K+V = **5120 MiB**
- **q8_0**：1 342 177 280 × 34/32 B = 1 426 063 360 B = **1360 MiB（K）**；K+V = **2720 MiB**
- **q4_0**：1 342 177 280 × 18/32 B = 754 974 720 B = **720 MiB（K）**；K+V = **1440 MiB**

**结论（更正说明，措辞需要精确）**：
- 前文 §2.2 写的是「35B-A3B **f16** = **5.00 GiB**（= 5120 MiB）」，与实测日志 **5120.00 MiB 完全一致**，不是少算一半。
- 前文 §4.2/§4.3 表头写的是「KV **q8_0** 2.72 GiB / 2720 MiB」，那是 q8_0 的值（1360 K + 1360 V），也不是少算一半——真正"只算一半"的数会是 1360（只算 K）。
- §2.1 表格里的「元素数(K+V)/token = 10 240」已经是 2 head × (256 K + 256 V)，K 与 V 都已计入。
- **真正需要补的是实测覆盖**：runner-a 这次用的是 `-ctk f16 -ctv f16`，所以 **q8_0 = 2720 MiB 仍是【待实测】**。预期日志：`size = 2720.00 MiB, K (q8_0) 1360 MiB, V (q8_0) 1360 MiB`（见 §16 E6）。
- 换句话说：**没有需要改掉的错数，需要改的是"哪些数已被实测覆盖"**——f16 段现在标【实测=算术一致】，q8_0/q4_0 段仍是【算术】。
- **lead 已正式撤回该更正（读表误判）**：确认 2720 MiB 就是 q8_0 的 K+V，f16 = 5120 MiB 与本节预测一致。按 lead 要求，§2.2 的 35B-A3B **f16** 行已标为【**实测 = 算术一致**】；q8_0 = 2720 / q4_0 = 1440 保持【算术】，等 E6 补一次启动日志。

同理 dense 27B：f16 = 16 384 MiB、q8_0 = 8704 MiB、q4_0 = 4608 MiB（16 层 × 4 head × 512）——**均未实测**。

### 13.2 循环态：预测 62.81 MiB = 实测 62.81 MiB ✅

§2.3 的 30 层 × (24 576 + 524 288) 元素 × 4 B = **62.81 MiB**，与实测一致。这条也顺带证明「循环态 F32 硬编码、与 -ctk/-ctv 无关」是对的：runner-a 用的是 f16 KV，循环态仍按 F32 算。

### 13.3 显存分解对账（实测 buffer vs 本报告 §8.2 预测）

| 项 | 实测【T1】 | 本报告 |
|---|---|---|
| Vulkan0 model | 1280.74 MiB | 预测 1489.2 − 208.4（token_embd 留 CPU）= **1280.8 MiB** ✅ |
| CPU_Mapped model | 13570.58 MiB | 预测 专家 12480.0 + token_embd 208.4 + 注意力/共享/gate 882.9 = **13571.3 MiB** ✅ |
| Vulkan0 compute | 494.00 MiB | §4 按「留 1.0 GiB 计算图」预留 → 实测三项合计 **758.97 MiB**（我偏保守） |
| Vulkan_Host compute | 264.02 MiB | 同上 |
| output | 0.95 MiB | 同上 |
| KV f16 | 5120.00 MiB | 5120 MiB ✅ |
| **模型侧合计** | **7160.16 MiB = 6.99 GiB** | §8.2 写「≈7.5 GiB」（高估 0.5 GiB，因为多留了计算图） |

→ **固定显存开销（非专家权重 + 计算/输出缓冲）= 1280.74 + 494.00 + 264.02 + 0.95 = 2039.71 MiB**。从本节起所有预算表改用这个**实测常数**。

### 13.4 需要修正的旧结论（诚实清单）

| 旧结论（前文） | 实测后 | 处理 |
|---|---|---|
| §4.2 按 KV **q8_0** 给权重预算（N=13 等） | 实测走的是 **f16** KV，显存多花 2400 MiB | §15 用 f16 重算全表 |
| §4.2 预测 decode 上限 **80 t/s**（N=40） | 实测 **18.5 t/s** | **旧上限模型错了**：见 §14 |
| §4.2 预测预填 262144 = 22–33 分钟 | 实测 5337 tok @231 t/s → 外推 ≈ **19 分钟** | 同量级，方向对 |
| §4.1 的「KV 放显存还是内存差不多」 | 只对 dense 27B 成立 | MoE 不成立：每 token 实际搬运仅 390 MiB，KV 立刻成为主要项（见 §15.4 末注） |

---

## 14. 【补充】实测 18.5 t/s vs 旧上限 80–144 t/s：差 4–8 倍，原因既不是带宽也不是算力

### 14.1 实测事实【T1 runner-a】

配置：`-ngl 99 --n-cpu-moe 40 -c 262144 -ctk f16 -ctv f16 -fa on -t 4 -np 1 -ctxcp 4`

| 指标 | 实测 |
|---|---|
| decode | **18.4–18.7 t/s（53–54 ms/token）** |
| prefill | 185 tok → 93.6 t/s（TTFT 1.98 s）；5337 tok → **231.4 t/s**（TTFT 23.1 s） |
| 进程 CPU | 0.6–2.9 核 |
| 显存（模型侧） | ≈7.0 GiB（含桌面共 10.22–10.36 GB） |
| 可用内存 | 17.2 GB |

### 14.2 先证伪两个直观假设

- **不是 CPU 算力**：激活专家 FLOPs = 2 × 1.007e9 ≈ 2.0 GFLOP/token；÷ 54 ms = **37 GFLOP/s**，只有 4 线程 AVX2 峰值（约 600 GFLOP/s）的 **6%**。
- **不是内存带宽**：390.0 MiB/token ÷ 54 ms = **7.57 GB/s**，远低于 45 GB/s。
- **也不是纯 PCIe 带宽**：390.0 MiB = 408.9 MB，按 PCIe 4.0 x16 有效 20–25 GB/s 只需 **16–20 ms**，实测 54 ms 慢了约 3 倍。所以"PCIe 带宽不够"解释不了 54 ms；能解释它的是**每段传输的固定开销**或 **CPU 侧算子粒度开销**。

### 14.3 【源码】关键事实：**decode 时 MoE 根本不跑在 GPU 上**

| 环节 | 文件:行 | 事实 |
|---|---|---|
| 调度器选后端 | ggml/src/ggml-backend.cpp:967-980 | 权重在 **host 内存**时，只有更高优先级后端 `supports_op` 且 `offload_op` 为真才把算子交给 GPU（cause "1.off"）；否则返回权重所在后端（= **CPU**） |
| Vulkan 是否愿意接 | ggml/src/ggml-vulkan/ggml-vulkan.cpp:15900-15904 | `offload_op = ggml_vk_get_op_batch_size(op) >= op_offload_min_batch_size` |
| batch 怎么算 | ggml/src/ggml-vulkan/ggml-vulkan-debug.cpp:772-775 | `GGML_OP_MUL_MAT_ID` → 返回 `op->ne[2]` = **批里的 token 数** |
| 阈值 | ggml-vulkan.cpp:16038 | 默认 **32**，可用环境变量 `GGML_OP_OFFLOAD_MIN_BATCH` 覆盖 |
| 真接过去时怎么搬 | ggml-backend.cpp:1693-1757 | 专门优化：**只复制被路由到的专家**，并把"连续的专家"合并成一段 |

推论：
- **decode（batch = 1 token/序列）**：1 < 32 → Vulkan 拒绝 offload → **MoE 算子留在 CPU**，只从内存读被路由到的 8 个专家。
- **prefill（ubatch = 512 ≥ 32）**：MoE 算子交给 GPU → **专家权重必须过 PCIe**，搬的是"用到的专家"。512 token 的 top-8 路由几乎覆盖全部 256 个专家 ⇒ 每层几乎整库搬运。

这也解释了"只用 0.6–2.9 核"：CPU 确实在算，但被切成 **960 个极小的 matvec**（40 层 × 8 专家 × 3 矩阵），每次调用都要过一次 4 线程栅栏。

### 14.4 PCIe 搬运模型（lead 要的那份）——它对应的是 **prefill**，不是 decode

**每 token 激活专家字节（batch=1，top-8 去重后 8 个不同专家）【GGUF实测 + 算术】**：
- 20 层 Q3_K（idx 0-9 与 30-39）：每专家 3 × 440 KiB = **1.289 MiB**；8 个 = 10.3125 MiB/层 → **206.25 MiB**
- 20 层 IQ3_XXS（idx 10-29）：每专家 3 × 392 KiB = **1.1484 MiB**；8 个 = 9.1875 MiB/层 → **183.75 MiB**
- **合计 390.00 MiB = 408.9 MB / token**

| 情形 | 每 token 搬运量 | 纯带宽模型（20–25 GB/s） | 实测 | 判定 |
|---|---|---|---|---|
| decode 若真走 PCIe（960 段，每段约 428 KB） | 408.9 MB | 16–20 ms → **50–61 t/s** | 54 ms → 18.5 t/s | **不吻合**（差 3 倍）⇒ 要么没走 PCIe（源码说是这样），要么每段约 40 us 固定开销 |
| prefill（ubatch=512，每层用到≈全部 256 专家） | **13 090 MB / ubatch = 25.6 MB/token** | 0.52–0.65 s/ubatch → 787–985 t/s | 2.21 s/ubatch → 231 t/s | 等效 **5.9 GB/s**；与"固定开销型"模型吻合 |

**两层结论**：
1. decode 的 54 ms **不是 PCIe 带宽**问题，而是 **CPU 侧 960 次微小算子的固定开销 + 低并行度流式读取**，等效 7.57 GB/s。
2. PCIe 模型在 prefill 阶段成立，但同样只有"等效 ~6 GB/s"，而非理论 20–25 GB/s（Vulkan 走暂存 buffer + 分批提交 + 与计算串行）。

### 14.5 为什么两条不同路径会得到同一量级的"等效速率"

- decode：CPU 侧 390.0 MiB ÷ 54 ms = **7.57 GB/s**
- prefill：PCIe 侧 13 090 MB ÷ 2.21 s = **5.9 GB/s**

量级一致（差 28%），但机制不同（前者=算子粒度开销，后者=DMA/暂存/串行开销）。这是【算术+推断】，需用 §16 实验判定，**不要当结论引用**。

### 14.6 由该模型直接推出的预填充优化（高价值，待实测）

若 prefill 代价 ≈（专家库字节 × ubatch 数）÷ 速率，则**每 token 搬运量 = 12 480 MiB ÷ ubatch_tokens**：

| `-ub` | 每 token 搬运 | @6 GB/s | 预测 prefill |
|---|---|---|---|
| 512（默认） | 25.6 MB | 4.3 ms | **233 t/s**（实测 231 t/s ✅ 模型自洽） |
| 1024 | 12.8 MB | 2.1 ms | ~470 t/s |
| 2048 | 6.4 MB | 1.07 ms | ~935 t/s（受 GPU 算力上限约束） |

代价：Vulkan compute buffer 随 ubatch 增长（实测 ub=512 时 494 + 264 MiB，ub=2048 预计约 3 GiB），且 KV 需容纳这么大的物理批。**建议 runner-a 用同一 prompt 对比 `-ub 512 / 1024 / 2048` 的 prefill tok/s。**

---

## 15. --n-cpu-moe N 扫描预测表【算术，待 T1 实测验证】

### 15.1 模型（用 N=40 实测点标定）

```
每 token CPU 侧专家字节(N) = Σ(i<N) 8 × per_expert(i)     // per_expert: Q3_K 层 1.289 MiB, IQ3_XXS 层 1.148 MiB
t_cpu(N)   = 54.0 ms × CPU字节(N) ÷ 390.0 MiB             // N=40 实测点线性外推
t_total(N) = t_gpu_fixed + t_cpu(N)                       // t_gpu_fixed = 3–8 ms（算术估计，未标定）
显存(N)    = 2039.71 MiB(实测固定开销) + KV + Σ(i>=N) expert(i)
```

### 15.2 预测表（KV = **f16**，即 runner-a 实测配置）

| N | GPU 专家 MiB | 显存(模型侧) MiB | GiB | 每token CPU 专家 MiB | t_cpu ms | 预测 t/s (a=3/5/8 ms) | 12 GiB 红线 | 13.4 GiB 可用 |
|---|---|---|---|---|---|---|---|---|
| **40**（实测点） | 0 | 7160 | 6.99 | 390.0 | 54.0 | 17.5 / 16.9 / 16.1 | ✓ | ✓ |
| 32 | 2640 | 9800 | 9.57 | 307.5 | 42.6 | 21.9 / 21.0 / 19.8 | ✓ | ✓ |
| **24** | 5064 | 12224 | 11.94 | 231.8 | 32.1 | 28.5 / 27.0 / 24.9 | **✓（N\*）** | ✓ |
| 16 | 7416 | 14576 | 14.23 | 158.3 | 21.9 | 40.1 / 37.2 / 33.4 | ✗ | ✗ |
| 8 | 9840 | 17000 | 16.60 | 82.5 | 11.4 | 69.3 / 60.9 / 51.5 | ✗ | ✗ |
| 0 | 12480 | 19640 | 19.18 | 0.0 | 0.0 | 333 / 200 / 125 | ✗ | ✗ |

> 实测校验点：N=40 → 预测 16.1–17.5 t/s，实测 **18.4–18.7 t/s**。说明 `t_gpu_fixed` 实际小于 3 ms（趋近 0），即 decode 时间几乎**全部**由 CPU 侧专家搬运决定。

### 15.3 全部专家放显存需要多少显存？放不下

| 情形 | 模型侧显存 | 结论 |
|---|---|---|
| KV f16 + 专家全上卡（N=0） | 2039.71 + 5120 + 12480 = **19 640 MiB = 19.18 GiB** | 16 GiB 卡（桌面占 2.87 GB，可用 13.4 GiB）**放不下** |
| KV q4_0 + 专家全上卡 | 2039.71 + 1440 + 12480 = **15 960 MiB = 15.59 GiB** | 仍放不下（连 16 GiB 物理显存都不够） |
| 零 KV 理论极限 | 2039.71 + 12480 = **14 520 MiB = 14.18 GiB** | 仍超红线 |

→ **模型文件 13.64 GiB 本身就超过可用显存，全专家上显存在这个量化/这张卡上不可能**，所以 **N\* 必然 > 0**。

### 15.4 理论最优 N = 红线内**最小**的 N

理由：多留一层专家在 CPU 只多花约 **1.35 ms/token**（Q3_K 层 8 专家 10.31 MiB ÷ 7.57 GB/s），却**换不到任何显存收益**（KV 与非专家权重都不动）。所以最优就是"刚好放进红线"的最小 N：

| KV 类型 | 红线 | N\* | 显存(模型侧) | 每 token CPU 专家 | 预测 t/s |
|---|---|---|---|---|---|
| **f16**（实测配置） | 12 GiB | **24** | 12 224 MiB = 11.94 GiB | 231.8 MiB | 25–28 |
| **q8_0** | 12 GiB | **16** | 12 176 MiB = 11.89 GiB | 158.3 MiB | 33–40 |
| **q4_0** | 12 GiB | **12** | 12 072 MiB = 11.79 GiB | 121.5 MiB | 40–50 |
| f16 | 13.4 GiB 可用 | 19 | 13 694 MiB = 13.37 GiB | 185.8 MiB | 30–35 |
| q8_0 | 13.4 GiB 可用 | 11 | 13 646 MiB = 13.33 GiB | 112.3 MiB | 42–54 |

**KV 降一档换专家上卡的账**：f16 → q8_0 省 2400 MiB，可多放 **7 层**专家（约 2310 MiB），减少约 **10 ms/token** ⇒ 预测从 25–28 t/s 提到 33–40 t/s。**这是当前性价比最高的一步**（代价是 KV 量化，需先验证质量可接受）。

**重要修正**：以上 N\* 假设"KV 全在显存"。若改用 `-nkvo` 把 KV 放内存，专家可以全部上卡，但每 token 要多从内存读 5120 MiB 的 KV——按实测等效 7.6 GB/s 算要多约 **670 ms/token**，**绝对不可取**。这修正了我前文 §4.1 的结论：那条"KV 放显存还是内存差不多"只在"权重占绝对主导"的 dense 27B 上成立；对 MoE **不成立**，因为 MoE 每 token 实际搬运量只有 390 MiB，KV 立刻成为主要项。

---

## 16. 给 runner-a 的判定实验（一次一个，都很快）

| # | 实验 | 目的 | 结果怎么读 |
|---|---|---|---|
| **E1** | `GGML_OP_OFFLOAD_MIN_BATCH=1` 启动同一配置 | 强制 decode 的 MoE 也走 GPU + PCIe | 明显变快（>40 t/s）→ CPU 路径是瓶颈且 PCIe 高效，可长期用该 env；无变化/变慢 → 小事务固定开销主导，维持默认 32 |
| **E2** | `GGML_OP_OFFLOAD_MIN_BATCH=1000000` | 强制 prefill 的 MoE 也走 CPU（不过 PCIe） | prefill 明显变快 → §14.6 的 PCIe 模型成立 |
| **E3** | 同配置 `-t 1` vs `-t 4` vs `-t 8` | 验证"960 个小算子线程栅栏开销" | `-t 1` 更快/持平 → 栅栏开销确认；`-t 8` 线性变快 → 该解释要改 |
| **E4** | 同长度 prompt 跑 `-ub 512 / 1024 / 2048` | 验证 §14.6 的 ubatch 放大效应 | 预填 tok/s 接近翻倍 → 成立 |
| **E5** | `--n-cpu-moe 24`（f16 KV 的 N\*） | 验证 §15.2 预测 | 预测 25–28 t/s；明显偏低 → `t_gpu_fixed` 被低估 |
| **E6** | `-ctk q8_0 -ctv q8_0` 启动日志 | 补 q8_0 KV 实测（§13.1 唯一未覆盖项） | 预期 `size = 2720.00 MiB, K (q8_0) 1360 MiB, V (q8_0) 1360 MiB` |
| **E7** | `--n-cpu-moe 16` + `-ctk/-ctv q8_0` | 验证 §15.4 的"KV 换专家"最优点 | 预测 33–40 t/s，显存 11.89 GiB |

---

## 17. 追加部分速查

| 问题 | 答案 |
|---|---|
| 35B-A3B f16 KV | **5120 MiB（K 2560 + V 2560）= 预测 = 实测** ✅ |
| 35B-A3B q8_0 / q4_0 KV | 2720 / 1440 MiB（**算术，未实测**） |
| 循环态 | 62.81 MiB（预测 = 实测）✅；F32 硬编码，与 -ctk/-ctv 无关 |
| 固定显存开销（实测） | **2039.71 MiB**（非专家权重 1280.74 + 计算/输出 758.97） |
| 每 token 激活专家搬运量 | **390.00 MiB = 408.9 MB**（8/256，Q3_K + IQ3_XXS 混合） |
| decode 为什么只有 18.5 t/s | 【源码】batch=1 < 32 ⇒ MoE 跑在 **CPU**；960 次微小 matvec 的固定开销，等效 7.57 GB/s |
| PCIe 模型什么时候成立 | **prefill**（ubatch ≥ 32，MoE 被 offload 到 GPU，只搬用到的专家）⇒ 25.6 MB/token @ ub=512 |
| 全专家上显存 | **不可能**：19.18 GiB（f16 KV）／15.59 GiB（q4_0 KV）／14.18 GiB（零 KV） |
| 12 GiB 红线下的最优 N | f16 KV → **24**；q8_0 → **16**；q4_0 → **12** |
| 最划算的一步 | f16 KV 降 q8_0，多放 7 层专家，预计 +8~12 t/s |

---

## 18. E1 判定逻辑与路线分叉（给 lead 决定路线用）【算术，不跑模型】

### 18.1 E1 在判定什么

**E1**：用 `GGML_OP_OFFLOAD_MIN_BATCH=1` 启动与实测**完全相同**的配置，跑同一段 decode。
它把 §14.3 的源码分叉**强制翻面**：让 decode（batch=1）的 MoE 也被 Vulkan 接过（走 PCIe，只搬被路由到的专家）。

三个竞争模型对 N=40 的预测：

| 模型 | 假设 | 每 token 搬运 | 预测 t_total | 预测 t/s |
|---|---|---|---|---|
| **M-CPU**（现状） | MoE 在 CPU，等效 7.57 GB/s，960 次算子开销 | 408.9 MB | 54 ms | **18.5（= 实测，已标定）** |
| **M-PCIe-bw** | MoE 在 GPU，PCIe 有效 20–25 GB/s | 408.9 MB | 16.4–20.4 ms + a(2–5 ms) = 18.4–25.4 ms | **39–54** |
| **M-PCIe-ovh** | MoE 在 GPU，但 960 段每段有约 40 us 固定开销 | 408.9 MB | 约 54 ms | 约 18.5 |

**判定阈值：>40 t/s ⇒ Branch A（M-PCIe-bw）；≈18 t/s ⇒ Branch B（M-CPU 或 M-PCIe-ovh）。**

> 注意：Branch B 的两种可能对**配置选择没有区别**——无论算子在 CPU 还是在 PCIe 上，支配项都是「每 token 需搬运的专家字节 ÷ 约 7.6 GB/s」，后续优化同解。唯一的例外是：若为 M-PCIe-ovh，则"增大批"（推测解码/更大 ubatch）可能提升有效效率，值得在 E1 之后补测一次 batch>1 的 decode。

### 18.2 Branch A（E1 > 40 t/s）：PCIe 路径高效 → 组合最优解

新成本模型：`t = a + (Σ(i<N) 8 × per_expert(i)) ÷ 20–25 GB/s`，`a = 2–5 ms`（非专家部分 + 注意力，算术估计）。
约束：12 GiB 红线、**KV 必须留显存**（`-nkvo` 对 MoE 不可取）、非专家权重全在 GPU（实测固定开销 2039.71 MiB）。

| 方案 | KV | N | 显存(模型侧) | 每 token PCIe | 预测 decode | 备注 |
|---|---|---|---|---|---|---|
| **A0 低显存** | f16 5120 | 40 | 7 160 MiB = 6.99 GiB | 408.9 MB | **42–49 t/s** | 显存最省，可与游戏/浏览器共存；相对现状 18.5 t/s 提升最大 |
| A1 保真 | f16 5120 | 24 | 12 224 MiB = 11.94 GiB | 243.0 MB | 58–77 t/s | KV 零量化 |
| **A2 均衡（推荐）** | **q8_0 2720** | **16** | 12 176 MiB = 11.89 GiB | 165.9 MB | **75–105 t/s** | KV 量化一档，换 8 层专家上卡 |
| A3 极限 | q4_0 1440 | 12 | 12 072 MiB = 11.79 GiB | 127.4 MB | 88–128 t/s | KV 质量风险最大 |
| A2' 显存吃紧回退 | q8_0 2720 | 18 | 11 588 MiB = 11.32 GiB | 185.4 MB | 71–96 t/s | 留 0.57 GiB 给 offload 拷贝 buffer |
| A2'' 更保守 | q8_0 2720 | 20 | 11 000 MiB = 10.74 GiB | 204.8 MB | 66–88 t/s | 留 1.15 GiB 给拷贝 buffer |

**Branch A 组合拳（4 步）**：
1. 启动脚本里永久加 `set GGML_OP_OFFLOAD_MIN_BATCH=1`（Vulkan 设备初始化时读取，必须在启动前设）；
2. KV 降一档：`-ctk q8_0 -ctv q8_0`，并把 `--n-cpu-moe` 从 40 降到 **16**（若显存峰值超线，先退到 20，再退 18）；
3. 预填充加 `-ub 2048`（§14.6，预测 231 → 约 935 t/s，262144 冷预填从约 19 分钟降到约 5 分钟）；
4. 保留 `--spec-type ngram-mod`：decode 变快后，接受率带来的收益按 t/s 线性放大。
**显存账（A2）**：2039.71(实测固定) + 2720(q8_0 KV) + 7416(专家 16–39) = **12 175.71 MiB = 11.89 GiB** ✓ 红线内。
**新增风险**：强制 offload 后，调度器要在 GPU 上为拷贝目标开 buffer（ggml-backend.cpp:1684 附近的 `input_cpy`），实测 494+264 MiB 的 compute 可能变大。**E1 必须同时记录显存峰值**；超线就按 A2'' → A2' 退。

### 18.3 Branch B（E1 仍约 18 t/s）：搬运效率锁在约 7.6 GB/s → 最优 N 与 KV 档位

成本模型：`t = a + (Σ(i<N) 8 × per_expert(i)) ÷ 7.57 GB/s`，`a = 2–5 ms`。
约束同上：12 GiB 红线、**`-nkvo` 不可用**（KV 放内存会让每 token 多读 5120 MiB，约 +670 ms，见 §15.4 末注）、KV 必须留显存。

| 方案 | KV | N | 显存 | 每 token 搬运 | 预测 t | 预测 t/s | 相对现状(18.5) |
|---|---|---|---|---|---|---|---|
| B1 保真 | f16 5120 | 24 | 11.94 GiB | 243.0 MB | 34–37 ms | **27–29 t/s** | +50% |
| **B2 均衡（推荐）** | **q8_0 2720** | **16** | 11.89 GiB | 165.9 MB | 24–27 ms | **37–42 t/s** | +105% |
| B3 极限 | q4_0 1440 | 12 | 11.79 GiB | 127.4 MB | 19–22 ms | **46–53 t/s** | +160% |
| B4 维持现状 | f16 5120 | 40 | 6.99 GiB | 390.0 MiB | 54 ms | 18.5（实测） | — |

**Branch B 的追加杠杆**（按收益排序）：
1. **E3 的 `-t` 调优是免费的**：若 `-t 1` 消掉栅栏开销、等效速率升到 15–20 GB/s，上表整体上移约 2 倍（模型不变，只把常数 7.57 换成实测值重算）；
2. **KV 降档换专家上卡**（B4 → B2，+105%）；
3. **`-ub 2048` 只救 prefill**（232 → 约 935 t/s），对 decode 无影响；
4. 推测解码（ngram-mod）在 decode 变快后收益按 t/s 线性放大。

### 18.4 两分支的共同点（重要，避免误判"必须等 E1"）

无论 E1 走哪一支，**结构结论完全一致**：
- N = 红线内**最小**的 N；KV 必须留在显存；KV 越小越能多放专家；`-nkvo` 对 MoE 不可用（dense 27B 的结论不适用）。
- **E1 只决定绝对速度量级（18.5 → 27–128 t/s），不改变配置排序。**

所以 runner-a 的队列**不必等 E1 就能推进 B2/A2 的验证**；E1 的价值在于决定"要不要永久加那个环境变量"以及预期值。

---

## 19. 实验队列（按 信息量/成本 排序，含依赖与决策价值）

| 序 | 实验 | 成本 | 信息量 | 能回答什么 | 结果如何改变路线 | 依赖 |
|---|---|---|---|---|---|---|
| **1** | **E1**：`GGML_OP_OFFLOAD_MIN_BATCH=1` + 原配置 decode（**同时记录显存峰值**） | 5 min（1 次启动） | ★★★★★ | decode 的 MoE 到底在哪跑；搬运效率是 22 GB/s 还是 7.6 GB/s | >40 t/s → 走 §18.2 A2；≈18 → 走 §18.3 B2 | 无 |
| **2** | **E6+E7 合并**：`-ctk q8_0 -ctv q8_0 --n-cpu-moe 16` 启动 + decode | 5 min | ★★★★ | ① q8_0 KV 实测（预期 2720.00 MiB / K 1360 + V 1360）② N=16 的实测斜率 | 直接给出推荐配置的真实值；若 KV 数字不符 → §15 全部预算重算 | 若 E1 赢就带上它的 env |
| **3** | **E3**：同配置 `-t 1 / -t 4 / -t 8` | 10 min（3 次启动） | ★★★★ | 960 个小算子的线程栅栏开销是否真实 | `-t 1` 更快 → 免费提速，且要用新速率重算 §15；`-t 8` 线性变快 → §14 机制要改写 | 建议在 E1 之后，用胜出的 env |
| **4** | **E4**：同长度 prompt 跑 `-ub 512 / 1024 / 2048` | 8 min | ★★★★ | prefill 的 25.6 MB/token 模型是否成立 | 预填翻倍 → 262144 冷预填从约 19 min 降到约 5 min，直接改 §8 配置 | 无 |
| **5** | **E5**：`--n-cpu-moe 24`（f16 KV）同长度 decode | 5 min | ★★★ | 验证 §15.2 的斜率（每层约 1.35 ms） | 实测约 32–37 ms → 预测表可信，其余 N 可外推，不必逐个测 | 用 E3 选出的 `-t` |
| **6** | **E2**：`GGML_OP_OFFLOAD_MIN_BATCH=1000000`（强制 prefill 走 CPU） | 5 min | ★★ | prefill 的 PCIe 归属（机制确认） | prefill 变快 → §14.6 成立；无变化 → prefill 瓶颈在别处 | 与 E1 的 env 互斥 |
| **7** | **E1b**：若 E1 获胜，再测 E1 配置在 **batch>1**（推测解码或长 ubatch）下的 decode | 8 min | ★★ | M-PCIe-ovh 是否被"更大批 → 更长连续段"缓解 | 明显变快 → 应同时开 ngram-mod/MTP | E1 |

**建议执行波次（总计约 38 分钟 runner-a 机时，6–7 次启动）**：
- Wave 1（决定性）：**E1**
- Wave 2（拿推荐值+补账）：**E6+E7 合并**
- Wave 3（免费收益）：**E3**
- Wave 4（prefill 才救得了 262K）：**E4**
- Wave 5（验证预测表）：**E5**
- Wave 6（可选，机制闭环）：**E2 / E1b**

**每条实验统一记录模板**（否则结论没法回填到本报告）：
`decode t/s @ 空上下文` / `decode t/s @ 32K` / `prompt tok/s（同一 prompt）` / `TTFT` / `Vulkan0 model & compute MiB` / `KV self size MiB` / `进程 CPU 核数` / `可用内存`。

---

# 第二批追加：E1 实测回来后的重大修正（【实测，来自 T1 runner-a】+【源码】+【算术】）

> §20 与 §21 是**更正**，§22 是**重新标定**（推翻我自己的核心模型），§23 是重点问题，§24/§25 是队列与诚实结论。
> **§18.2 的 Branch A 表、§15.4/§18.3 的 N* 表已被本节取代**（原文保留以便对账）。

## 20. 更正 A：显存预算漏了桌面基线 —— lead 说得对，我原来的 N* 全部偏松

### 20.1 用 runner-a 的三点实测反标定，公式可以精确复现

    总显存_GB = 桌面基线 + (固定 2039.71 + KV + RS 62.81 + Σ(i>=N) 专家_i) × 1.048576 / 1000
    固定 2039.71 = Vulkan0 model 1280.74 + Vulkan0 compute 494.00 + Vulkan_Host compute 264.02 + output 0.95
    Σ(i>=N) 专家 = 实测分段值：L0-9 与 L30-39 每层 330 MiB，L10-29 每层 294 MiB

反解三点（f16 KV = 5120）：

| N | 专家 MiB | 模型侧 MiB | 反解桌面基线 GB | 实测总显存 | 公式复现 |
|---|---|---|---|---|---|
| 40 | 0 | 7 222.52 | 10.23 − 7.575 = **2.655** | 10.23 GB | 10.24 ✓ |
| 36 | 1 320 | 8 542.52 | 11.62 − 8.958 = **2.662** | 11.62 GB | 11.62 ✓ |
| 35 | 1 650 | 8 872.52 | 11.96 − 9.304 = **2.656** | 11.96 GB | 11.96 ✓ |

三点独立反解出同一个桌面基线 **2.66 GB**，公式与实测吻合到 **0.01 GB**，模型可用。
（lead 给的 2.87 GB 更保守，下表两列都给了。）

### 20.2 修正后的 N* 表（12 GB 红线）

| KV | base = 固定+KV+RS | 桌面 2.66 GB（标定值） | 桌面 2.87 GB（保守） |
|---|---|---|---|
| **f16 5120** | 7 222.52 | 专家上限 1 683 MiB → **N\*=35**（1 650 MiB，11.96 GB，余量仅 0.04 GB） | 上限 1 484 MiB → **N\*=36**（1 320 MiB，11.83 GB，余 0.17 GB） |
| q8_0 2720 | 4 822.52 | 上限 4 083 MiB → **N\*=28**（3 888 MiB，11.79 GB） | 上限 3 884 MiB → **N\*=29**（3 594 MiB，11.70 GB） |
| q4_0 1440 | 3 542.52 | 上限 5 363 MiB → **N\*=24**（5 064 MiB，11.69 GB） | 上限 5 164 MiB → **N\*=24**（5 064 MiB，11.90 GB） |

**我旧值（§15.4/§18：f16→24 / q8_0→16 / q4_0→12）全部偏松 8–12 层，作废。** 唯一错处是漏了桌面基线 2.66–2.87 GB；每层专家尺寸我用的本来就是实测分段值（Q3_K 层 1.289 MiB/专家、IQ3_XXS 层 1.148 MiB/专家 → 330/294 MiB），不是平均值。

### 20.3 N=16 方案（我原来主推的 A2/B2）作废

按标定公式，q8_0 KV + N=16 的模型侧 = 4 822.52 + 7 416 = 12 238.52 MiB = 12.83 GB，**加桌面后约 15.5 GB** —— 与 lead 算的 15.4 GB 一致。**撤回该推荐。**

## 21. 更正 B：E1 实测 = Branch B，且比基线慢 3.1 倍（Branch A 表作废）

| 指标 | 基线（env 未设） | E1（GGML_OP_OFFLOAD_MIN_BATCH=1） | 解读 |
|---|---|---|---|
| decode | 18.44 t/s（54.22 ms/tok） | **5.94 t/s（168.27 ms/tok）** | GPU 路径慢 3.1 倍 |
| 进程 CPU | 约 3.6 核 | **0.89 核** | **算子确实搬到 GPU 了**（源码定位正确） |
| 显存 | 10.22–10.23 GB | **10.22–10.23 GB，未增加** | 拷贝复用已有 compute buffer，我担心的加 buffer 风险未发生 |
| Vulkan0 model / compute / KV / RS | 1280.74 / 494.00 / 5120.00 / 62.81 | **一字不差** | 同上 |
| prefill 185 tok | 86.82 t/s | 78.62 t/s | 略降 |

**机制结论**：batch=1 时，同一个 MoE 矩阵在 CPU 本地约 **0.356 ms/层**，走 PCIe 暂存 + GPU 派发约 **3.2 ms/层**（(168.27−40)/40），**差约 9 倍**。
⇒ **永久不要设 GGML_OP_OFFLOAD_MIN_BATCH=1**；Vulkan 的 "batch<32 不接" 不是 bug，是合理启发式。
⇒ §18.2 的 A0/A1/A2/A3 全部作废（那是 Branch A 假设下算的）。

## 22. 重新标定：decode 时间**不是**「专家字节 ÷ 带宽」——我的核心模型被实测否证

### 22.1 三点拟合

| N | 实测 ms/tok | 实测 t/s | 我的旧模型（字节比例）预测 | 偏差 |
|---|---|---|---|---|
| 40 | 54.22 | 18.44 | 54.0（标定点） | — |
| 36 | 52.30 | 19.12 | 46.9 | **−5.4 ms（预测过快 10%）** |
| 35 | 52.44 | 19.07 | 47.4 | **−5.0 ms（预测过快 10%）** |

线性拟合：**t(N) ≈ 39.98 + 0.356 × N ms**（三点残差 < 0.5 ms）。

### 22.2 两个必须承认的结论

1. **每层专家的边际成本只有 0.356 ms**，不是我算的 1.35 ms（差 3.8 倍）。把 5 层专家从内存搬到显存只赚 1.8 ms ⇒ **实测 +3.4%**（18.44→19.07），与 lead 判断一致。
2. **约 40 ms（占 74%）与 N 无关**：这是一笔每步固定开销，与专家放哪无关。

### 22.3 因此撤回的旧结论

| 旧结论 | 状态 |
|---|---|
| §15.4「KV 降档换专家上卡 = +105%，最划算一步」 | **撤回**。按新模型全空间只有 +3~12%（见 §22.4），不值得为速度量化 KV |
| §18.3 Branch B 表（27–53 t/s） | **作废**，以 §22.4 取代 |
| §15.2/§18 的 t_cpu = 54 ms × 字节比例 | **作废**，以 t(N) = 39.98 + 0.356N 取代 |

### 22.4 修正后的全空间预测（t(N) = 39.98 + 0.356N）

| 配置 | KV | N | 显存（桌面 2.66 / 2.87） | 预测 ms/tok | 预测 t/s |
|---|---|---|---|---|---|
| 现状 | f16 | 40 | 10.23 / 10.44 GB | 54.22（实测） | **18.44（实测）** |
| **稳妥推荐** | **f16** | **36** | **11.62 / 11.83 GB** | 52.80 | **18.9** |
| 贴线最快 | f16 | 35 | 11.96 / 12.17 GB | 52.44（实测） | **19.07（实测）** |
| KV 降档 | q8_0 | 28–29 | 11.79 / 11.70–11.90 GB | 50.0–50.3 | 19.9–20.0 |
| KV 极限 | q4_0 | 24 | 11.69 / 11.90 GB | 48.52 | 20.6 |

**整个 KV×N 空间只值 +12%（18.44 → 20.61 t/s）** ⇒ **KV 保持 f16（保质量），N 只按显存合规来选**。

### 22.5 那 40 ms 固定开销是什么？（候选机制，均【推断，待实测】）

| 候选 | 依据 | 判别实验 |
|---|---|---|
| (1) Vulkan 每步的节点派发/屏障开销 × 图节点数 | 40 层 × 数十个节点 ≈ 1000–2000 次 dispatch；每次 20–40 µs 正好 40 ms | GGML_SCHED_DEBUG=2 打印分裂与节点数（E9） |
| (2) ggml CPU 线程池 barrier/唤醒 | 与 (1) 同源（CPU 侧提交） | -t 1 / 4 / 8（E3'） |
| (3) 30 层线性注意力（gated delta net）的小核串行 | 每层多个小算子 | 用 -c 短上下文对比（E8） |
| (4) 长上下文 KV 读取（若 decode 测试在长 ctx 下做） | f16 262144 = 5120 MiB 在 GPU 上约 11 ms | -c 4096 vs -c 262144 同 N 对比（E8） |

## 23. 重点回答：怎么把「56 µs/算子」降下来？

### 23.1 先纠一处计数（影响杠杆判断）：每 token 是 **120 个算子**，不是 960

**【源码】** src/llama-graph.cpp:2004-2200 build_moe_ffn：每层 3 个 ggml_mul_mat_id 节点（gate_exps / up_exps / down_exps）→ **40 层 × 3 = 120 个 MUL_MAT_ID 节点/token**。
**【源码】** ggml/src/ggml-cpu/ggml-cpu.c:1665-1729：**8 个专家是在同一个节点内部循环处理的**（for cur_a in 0..n_as，未选中的用 matrix_row_counts==0 跳过），每个节点内部 1 次 barrier。
⇒ 「把 8 个小 matvec 合并」这件事 **llama.cpp 已经做了**；960 是"专家×矩阵对"的数量，不是算子数。
按节点重算：CPU 450 µs/节点、GPU+PCIe（env=1）1.40 ms/节点 —— **比值仍是 3.1 倍**，lead 的结论不受影响。

### 23.2 杠杆排序（按 预期收益 ÷ 成本）

| 序 | 杠杆 | 机理（源码/实测依据） | 预期收益 | 成本 | 风险 |
|---|---|---|---|---|---|
| **1** | **(c) 推测解码把 batch 抬到 ≥2（理想 ≥8）** | batch=B 时**节点数不变、每步产出 B 个 token**；且每个专家分到的行数 cne1=B，**B≥8 会触发 tiled 快速路径**（tiled.cpp:1241 ggml_tiled_min_batch(cne1) 即 cne1>=8；Q3_K 与 IQ3_XXS 都在支持列表 tiled.cpp:1177/1189；主开关 GGML_CPU_TILED_MM 默认开） | **+50% ~ +200%**（ngram-mod 在重复文本上更高；MTP 接受率更高） | 0（ngram-mod 约 16 MiB）或 +1.19–1.99 GB 权重（MTP） | 低 |
| **2** | **(a) -t 提高线程** | 可并行部分 = 0.356 ms/层 × 40 = **14.2 ms**；若 -t 8 线性则省约 7 ms | **0 ~ +15%**（54 → 47 ms） | 0（但破 -t 4 纪律） | 中（资源纪律） |
| **3** | **(d) 强制 tiled 内核** | batch=1 时 cne1=1 < 8，tiled 路径**不会**自动启用；GGML_CPU_TILED_MM_FORCE=1（tiled.cpp:583-591）可强制 | **未实测；可能 +0~+30%** | 0（一个环境变量） | 低（官方标注 test/bench only） |
| 4 | **(d) gate+up 张量合并** | 合并后 3 节点/层 → 2 节点/层（120→80）。但 GGUF 里是两个独立 Q3_K 张量，需重写 GGUF；且当前 40 ms 固定项与节点数的关系尚未证实 | 预计 ≤ 5% | 高（改模型文件） | 高 |
| 5 | **(b) -ub 增大** | decode 的物理批就是 1，-ub **对 decode 无效**；只对 prefill 有用（§14.6） | decode 0；prefill 231 → 约 470/935 t/s | 0 | 低（compute buffer 变大） |
| 6 | N / KV 档位 | §22.4：全空间只有 +12% | ≤ +12% | 显存 / 质量 | 低 |

**一句话**：**唯一能大幅改变 decode 的是"让每步多产几个 token"（推测解码）**；-t 与 GGML_CPU_TILED_MM_FORCE 是两个便宜的待测项；合并算子收益小、成本高，不建议现在做。

> 为什么推测解码在这里特别有效：它不是"少读权重"（MoE 每 token 只读 390 MiB，本来就不多），而是**把每步固定的约 40 ms 摊到 k 个 token 上**。若每步 55–65 ms 能确认 3 个 token，就是 **46–55 t/s**（对比 18.4）。

## 24. 实验队列 v2（替换 §19 的排序建议）

| 序 | 实验 | 成本 | 信息量 | 回答什么 | 结果如何改变路线 |
|---|---|---|---|---|---|
| **1** | **E7'**：--spec-type ngram-mod（n-max 16 / 32 / 64）+ 记 acceptance 与 t/s | 10 min | ★★★★★ | 关键杠杆 (c) 是否成立；每步能否确认 ≥2 token | 若 +50% 以上 → 立刻定为默认；再考虑上 MTP |
| **2** | **E3'**：-t 1 / 4 / 8 同配置 decode | 10 min | ★★★★ | 40 ms 固定项是否与 CPU 并行/barrier 有关 | -t 8 明显快 → 拿到免费收益并重估纪律 |
| **3** | **E3''**：GGML_CPU_TILED_MM_FORCE=1 | 5 min | ★★★★ | batch=1 强制 tiled 内核是否更快 | 快 → 免费提速；慢 → 确认 rows≥8 门槛合理 |
| **4** | **E8**：-c 4096 vs -c 262144（同 N，同 prompt） | 10 min | ★★★ | 40 ms 里有多少是 KV/长上下文项 | 差异大 → 上下文长度是成本项，记忆网关价值上升 |
| **5** | **E9**：GGML_SCHED_DEBUG=2 抓一次 decode 的节点/分裂统计 | 5 min | ★★★ | 验证「Vulkan 节点数 × 派发开销 = 40 ms」 | 节点数 1000+ → 机制坐实，后续只优化批 |
| **6** | **E4**：-ub 512 / 1024 / 2048 prefill | 8 min | ★★★★ | prefill 25.6 MB/token 模型与 262K 冷预填时长 | 有效 → 262144 冷预填 19 min → 约 5 min |
| **7** | **E5'**：--n-cpu-moe 36（f16）合规复测 + 显存复核 | 5 min | ★★★ | 验证 §20.2 的 N* 与 11.62 GB | 合规 → 定为默认配置 |
| **8** | **E6**：-ctk/-ctv q8_0 启动日志（只读日志） | 2 min | ★★ | q8_0 KV = 2720 MiB（K/V 各 1360） | 只在需要省显存时用 |
| **9** | **E2**：GGML_OP_OFFLOAD_MIN_BATCH=1000000 | 5 min | ★ | prefill 的 PCIe 归属（机制闭环） | 可选 |

**波次**：Wave1 = E7'（决定天花板）→ Wave2 = E3'/E3''（免费收益）→ Wave3 = E4（救 prefill）→ Wave4 = E5'+E8/E9（合规与机制）→ Wave5 = E6/E2（补账）。

## 25. 诚实结论：这台机器跑 35B-A3B @ 262144 的「最好结果」

### 25.1 当前已知条件下的最优配置

    -ctk f16 -ctv f16           # KV 不量化：全空间只差 8~12% 速度，不值得冒质量风险
    -ngl 99 --n-cpu-moe 36      # f16 下 12GB 红线内的安全档（模型侧 8542.52 MiB，含桌面 11.62 GB）
                                # 想再快 1.5% 可试 35（11.96 GB，余量仅 0.04 GB，不建议）
    -t 4 -tb 4                  # 待 E3' 确认能否放宽
    -ub 2048                    # 只影响 prefill（待 E4 确认）
    --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
    -c 262144 -np 1 -kvu -fa on --cache-prompt --cache-reuse 256 -ctxcp 4 -cms 32768

### 25.2 预期与不确定度

| 项 | 预期 | 不确定度 | 依据 |
|---|---|---|---|
| decode | **18.4–20.0 t/s**（不开推测）；**若 ngram-mod 有效则 36–55 t/s** | 不开推测 ±5%（3 点实测拟合）；开推测 **±50%**（接受率未知） | §22.4 + §23.2 |
| prefill | 231 t/s @ -ub 512；-ub 2048 若成立约 470–935 t/s | 大（未实测） | §14.6（与实测 231 自洽） |
| 262144 冷预填 | **19 分钟**（现状）→ **约 5 分钟**（-ub 2048 成立时） | 同上 | 5337 tok @231 t/s 实测外推 |
| 显存（模型侧） | 11.62 GB（N=36，f16） | ±0.2 GB（桌面波动） | 3 点标定，吻合 0.01 GB |
| 内存 | 专家库随 mmap 常驻，17.2 GB 可用下无额外拷贝 | — | 实测可用 17.2 GB |

### 25.3 这台机器的能力边界（三条硬结论）

1. **decode 天花板不在带宽、也不在算力，而在"每步固定约 40 ms + 120 个算子的粒度"**。提升手段只有"每步多产 token"（推测解码）与降低固定开销（待 E3'/E9 定位），**不是**调 N 或调 KV。
2. **KV 必须留显存，且不必量化**：-nkvo 会让每 token 多读 5120 MiB（不可用）；量化 KV 只赚 8–12%，却牺牲长上下文质量。
3. **262144 在 35B-A3B 上可行**（显存 11.6–12.0 GB 合规、prefill 5–19 分钟、decode 19+ t/s）；在 dense 27B 上不可行（§5：2.1–2.9 t/s、冷预填 4.6–8.8 小时）。

### 25.4 还没有答案的问题（诚实的"不知道"清单）

- 40 ms 固定开销的确切构成（只有候选机制，没有测量分离）。
- ngram-mod / MTP 在本模型上的实际接受率（决定 decode 能否到 36–55 t/s）。
- -ub 放大 prefill 是否真的成立（决定 262K 冷预填是 5 分钟还是 19 分钟）。
- q8_0 / q4_0 KV 的实测尺寸与质量影响（未跑）。
- 长上下文（32K–262K）下 decode 是否比空上下文明显变慢（E8 未做）。




