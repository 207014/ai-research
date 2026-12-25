# T1 报告：Qwen3.8-35B-A3B-Distill MTP APEX-I-MiniPlus-V2.1 Abliterated（GGUF）
## 下载校验 · 262144 满血加载 · 显存与速度实测

- 任务：共享任务 task-1（T1 保底路线：稀疏 MoE 35B-A3B）
- 执行：runner-a ｜ 日期：2026-09-30
- 机器：i5-13600K / 32GB（2x16GB DDR4-3467 双通道）/ AMD RX 6800 XT 16GB / Windows
- llama.cpp：D:/aimx/build/llama-vulkan/bin/Release/（build b1-2b129cc，Vulkan 后端）
- 说明：机器上已建 ASCII 结点 C:/aimodels -> C:/本地AI，llama bench/cli 走 ASCII 路径；两条路径指向同一目录。

> **本报告是参考性实测记录。用户最终选定 dense 27B（DavidAU Qwen3.8-27B-TurboFCFusion NEO-CODER-MAX）路线，35B-A3B 线路已按 lead 指令停止，262144 冷预填未实测。**

---

## 0. 结论摘要

1. **模型可无损加载 262144 满血上下文，不 OOM。** 日志实测每 slot n_ctx = 262144，与命令行 -c 262144 一致（已显式 --parallel 1，避免 -c 被 -np 整除切碎）。
2. **显存实测**：f16 KV + --n-cpu-moe 40 时总占用 **10.21~10.36 GB**（含桌面基线 2.87 GB），红线内。
3. **KV 实测 = 5120.00 MiB（f16）/ 2720.00 MiB（q8_0）**，262144 cells、10 层全注意力。T4 的 2720 MiB 是 q8_0 的正确值；f16 下应为 5120 MiB。
4. **RS（线性注意力循环态）= 62.81 MiB**，与 T4 预测的 62.8 MiB 完全一致。
5. **速度（-t 4，本机实测）**：decode **16.9~19.1 t/s**；prompt **231~471 t/s**；TTFT = prompt_ms（1.98 s @185tok / 23.1 s @5337tok / 135.6 s @21897tok）。**远低于 T4 的 80~144 t/s 上限**，原因已定位（见 §5.4）。
6. **瓶颈不是内存带宽、不是 CPU 算力、也不是 PCIe 搬专家**：
   - 线程 4→8：CPU 占用 3.59→7.69 核、速度仅 +1.6% ⇒ 每 token 串行固定延迟链。
   - 强制 Vulkan 接管 batch=1 的 MoE（GGML_OP_OFFLOAD_MIN_BATCH=1）反而**慢 3.1 倍**。
   - 把 5 层专家搬进显存只换来 +3.4%。
7. **推测解码**：MTP draft 最优 18.49 t/s（+4%，接受率 44.4%）；ngram-mod 最优 19.07 t/s（+7%）；n-max 越大越慢。**两者都不值得作为默认配置。**
8. **预填**：-ub 2048 把预填从 231 t/s 提到 **471.5 t/s（2.04 倍）**，代价是 compute buffer 494→1352.40 MiB。

---

## 1. 交付物与完整性校验

### 1.1 HF API 取得的权威元数据
仓库：IsValorum/Qwen3.8-35B-A3B-Distill-MTP-APEX-I-MiniPlus-V2.1-Abliterated-GGUF
接口：https://huggingface.co/api/models/<repo>/tree/main?recursive=true （原始 JSON 存 nex35b/meta/hf_apex_tree.json）

| 文件 | 字节数 | LFS sha256（HF oid） | 是否下载 |
| :--- | ---: | :--- | :--- |
| Qwen3.8-35B-A3B-Distill.APEX-I-MiniPlus-V2.1-Abliterated.gguf | 14,658,690,144 | 0dae47840f8115d894e74c5cd1a6aca27e01feaa4f07890a50bdcf7db4c56227 | 是 |
| mtp-Qwen3.8-35B-A3B-Distill-Q8_0.gguf | 1,990,650,112 | 6dc07405819c36492fc32ce40a2c709f647e0d2284facbbb6cca72b929e25021 | 是 |
| mtp-Qwen3.8-35B-A3B-Distill-Q4_0.gguf | 1,191,151,872 | e7c8e84223da9ff00fcd7e6a09269c48e3de73c3f6d9215382860b213eb400ea | 是 |
| mmproj-Q8_0.gguf | 614,194,720 | d526b0a3910992e2af1cf56aae8785f7f38942e7a875e60590f7049b5c7112ca | 否（文本任务不需要视觉投影器） |

落盘位置：C:/本地AI/nex35b/

### 1.2 下载原始命令
~~~
aria2c --input-file=C:/aimodels/logs/aria2_input.txt -x16 -s16 -k 8M -j 2 ^
       --continue=true --file-allocation=none --max-tries=20 --retry-wait=5 --timeout=60 ^
       --auto-file-renaming=false --allow-overwrite=false
~~~
输入文件每一项都带 HF 的 LFS oid 做校验：
~~~
https://huggingface.co/<repo>/resolve/main/<file>?download=true
  dir=C:/aimodels/nex35b
  out=<file>
  checksum=sha-256=<HF LFS oid>
~~~

### 1.3 校验结果（两重独立校验）
**第一重：aria2c 内建校验（对 HF LFS oid）—— 日志原文 3/3 通过**
~~~
[NOTICE] [CheckIntegrityCommand.cc:76] Verification finished successfully. file=C:/aimodels/nex35b/mtp-...-Q8_0.gguf
[NOTICE] [CheckIntegrityCommand.cc:76] Verification finished successfully. file=C:/aimodels/nex35b/mtp-...-Q4_0.gguf
[NOTICE] [CheckIntegrityCommand.cc:76] Verification finished successfully. file=C:/aimodels/nex35b/Qwen3.8-35B-A3B-Distill.APEX-I-MiniPlus-V2.1-Abliterated.gguf
~~~
**第二重：独立复核 certutil -hashfile <file> SHA256（原始输出存 nex35b/meta/certutil_raw.txt）**

| 文件 | 实测 sha256 | 与 HF oid | 用时 |
| :--- | :--- | :---: | ---: |
| 主模型 14.66 GB | 0dae47840f8115d894e74c5cd1a6aca27e01feaa4f07890a50bdcf7db4c56227 | **一致** | 10.1 s |
| mtp Q8_0 1.99 GB | 6dc07405819c36492fc32ce40a2c709f647e0d2284facbbb6cca72b929e25021 | **一致** | 1.4 s |
| mtp Q4_0 1.19 GB | e7c8e84223da9ff00fcd7e6a09269c48e3de73c3f6d9215382860b213eb400ea | **一致** | 0.9 s |

> 下载过程中 20:49:35 主文件出现一次 SSL/TLS handshake failure（aria2c 自动重试成功），最终校验通过，文件字节数与 HF 完全一致。

---

## 2. 模型几何（实测自 GGUF 元数据，非推测）

用只读 gguf-py 读取（脚本 nex35b/bench/gguf_info.py，733 个张量逐个字节数存 nex35b/meta/gguf_tensors.json）：

| 项 | 实测值 |
| :--- | :--- |
| 架构 | qwen35moe |
| block_count | **40** |
| context_length | **262144** |
| embedding_length | 2048 |
| attention.head_count / head_count_kv | 16 / **2** |
| attention.key_length / value_length | **256 / 256** |
| full_attention_interval | **4** ⇒ 全注意力层 = L3,7,11,...,39 共 **10 层**（其余 30 层为线性注意力/DeltaNet，recurrent_layers 在 3,7,11,... 为 false） |
| expert_count / expert_used_count | **256 / 8** |
| expert_feed_forward_length / expert_shared_ffn_length | 512 / 512 |
| ssm.inner_size / state_size / group_count / conv_kernel / time_step_rank | 4096 / 128 / 16 / 4 / 32 |
| rope.dimension_count / freq_base | 64 / 10,000,000 |
| 张量总数 | 733 |
| 全模型总大小 | **13969.1 MiB**（14.66 GB，与磁盘字节数吻合） |
| 专家张量合计 | **12480.0 MiB**（占 89.3%） |
| 非专家张量合计 | **1489.1 MiB** |
| 每层专家字节 | **L0-9 与 L30-39：330 MiB/层；L10-29：294 MiB/层** |
| llama.cpp 报的 ftype | IQ3_XXS - 3.0625 bpw |
| global 张量 | output.weight 397.85 MiB（Q6_K）、token_embd.weight 208.4 MiB（Q4_K） |

**MTP draft GGUF（实测）**：23 个张量；Q8_0 = **1888.0 MiB**、Q4_0 = **1125.5 MiB**；同为 qwen35moe、block_count = 41（多出的 blk.40 即 MTP 头，含 blk.40.nextn.eh_proj.weight），词表 248320。

---

## 3. 262144 满血加载验证（核心交付）

### 3.1 原始命令
~~~
llama-server.exe ^
  -m C:/aimodels/nex35b/Qwen3.8-35B-A3B-Distill.APEX-I-MiniPlus-V2.1-Abliterated.gguf ^
  -c 262144 -ctk f16 -ctv f16 -fa on -t 4 -ngl 99 --n-cpu-moe 40 ^
  --parallel 1 -ctxcp 4 -b 512 -ub 512 ^
  --host 127.0.0.1 --port 8098 --jinja --no-warmup -v ^
  --slot-save-path C:/aimodels/nex35b/slots
~~~
结果：**加载成功，/health 返回 {"status":"ok"}，无 OOM。**

### 3.2 启动日志原文（nex35b/bench/server_verify.log，-v 抓取）
~~~
llama_context: n_ctx                 = 262144
llama_context: n_ctx_seq             = 262144
llama_context: n_batch               = 512
llama_context: n_ubatch              = 512
llama_context: flash_attn            = enabled
llama_context: kv_unified            = false
slot   load_model: id  0 | task -1 | new slot, n_ctx = 262144
load_tensors: offloaded 41/41 layers to GPU
load_tensors:   CPU_Mapped model buffer size = 13570.58 MiB
load_tensors:      Vulkan0 model buffer size =  1280.74 MiB
llama_kv_cache: size = 5120.00 MiB (262144 cells,  10 layers,  1/1 seqs), K (f16): 2560.00 MiB, V (f16): 2560.00 MiB
llama_memory_recurrent:    Vulkan0 RS buffer size =    62.81 MiB
llama_memory_recurrent: size =   62.81 MiB (     1 cells,  40 layers,  1 seqs  0 rs_seq), R (f32): 2.81 MiB, S (f32): 60.00 MiB, P (f32): 0.00 MiB
sched_reserve:    Vulkan0 compute buffer size =   494.00 MiB
sched_reserve: Vulkan_Host compute buffer size =   264.02 MiB
llama_context: Vulkan_Host  output buffer size =     0.95 MiB
~~~
另有一条告警（原样记录）：
~~~
W llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance
~~~
（--load-mode none 未实测。）

### 3.3 命令行 -c 与日志每 slot 真实 n_ctx 对照（按 lead 要求单列）

| 项 | 值 |
| :--- | :--- |
| 命令行 | -c 262144 + --parallel 1（显式 np=1） |
| 日志 llama_context | n_ctx = 262144，n_ctx_seq = 262144 |
| 日志 slot | new slot, n_ctx = 262144 |
| 结论 | 三者一致，**没有被 -np 切碎** |

### 3.4 KV / RS 实测 vs T4 预测

| 项 | T4 预测 | **实测** | 判定 |
| :--- | ---: | ---: | :--- |
| KV self（f16，262144） | 2720 MiB | **5120.00 MiB** | 偏差 2400 MiB（T4 的值实为 q8_0 的值） |
| KV self（q8_0，262144） | 2720 MiB | **2720.00 MiB** | **精确吻合** |
| RS 循环态 | 62.8 MiB | **62.81 MiB** | **精确吻合** |

**KV 正确算式**（我的推导，与日志逐位吻合）：
10 层 x 262144 位置 x (2 kv_heads x 256 head_dim) x 2(K,V) x 2 B(f16) = 5.3687e9 B = 5120 MiB
q8_0 为 8.5 bit/权重，5120 x 8.5/16 = 2720 MiB。

### 3.5 -ctxcp 说明
- 该 build 的 -ctxcp / --ctx-checkpoints **默认 32**；按 lead 要求本次全部实验显式使用 **-ctxcp 4**。
- **实测**：-ctxcp 4 + 空上下文时 llama_memory_recurrent: size = 62.81 MiB (1 cells, ...)。
- **未实测**：默认 -ctxcp 32 的实际占用对比（T4 的「32 份约 1.96 GiB」是算术推算，非本机实测，本报告不背书）。

---

## 4. 显存与内存实测

测量方法：Get-Counter 取本机 RX 6800 XT 实例 luid_0x00000000_0x000126e1_phys_0 的 Dedicated Usage（**含桌面占用**）；内存用 Available MBytes；采集脚本 nex35b/bench/gpu_sampler.ps1 与 monitor.ps1，原始 CSV 见 §9。

| 配置 | 桌面基线 | 总显存（含桌面） | 可用内存 |
| :--- | ---: | ---: | ---: |
| f16 KV + N=40 + ub512（空闲） | 2.87 GB | **10.21~10.23 GB** | 17.2 GB |
| f16 KV + N=40 + ub512（推理中峰值） | — | **10.36 GB** | 6.8 GB |
| q8_0 KV + N=40 + ub512 | — | **7.68~7.70 GB** | — |
| q8_0 KV + N=40 + ub2048 | — | **8.08 GB** | 8.9 GB |
| f16 KV + N=35（合规最快档） | — | **11.96 GB** | 9.1 GB |
| f16 KV + N=34 | — | **12.31 GB ⇒ 超线，脚本拦截跳过** | — |
| 早期 f16 KV + q4_0 KV + N=23 | 2.87 GB | 空闲 11.99 GB、**推理中 12.03 GB ⇒ 超线** | — |

**模型侧显存分解（日志实测，f16/N=40）**：非专家 1280.74 + KV 5120.00 + RS 62.81 + compute 494.00 = **6957.55 MiB ≈ 7.30 GB**；叠加桌面 2.87 GB ≈ 10.2 GB，与计数器读数一致。

**内存纪律**：全程 Available MBytes 最低 **6,805 MB**，从未接近 2 GB 红线；llama-server 私有内存峰值约 9,878 MB（mmap 的 13.57 GB 专家权重计在 page cache）。

---
## 5. 速度实测矩阵（除注明外全部 -t 4）

### 5.1 长提示三档（f16 KV、N=40、ub512、请求带 ignore_eos）

| 提示 token | prompt ms | **prompt t/s** | **decode t/s** | ms/token | 显存峰值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 185 | 1,975.9 | 93.63 | 18.73 | 53.40 | 10.36 GB |
| 5,337 | 23,066.9 | 231.37 | 18.40 | 54.36 | — |
| 21,897 | 135,590.8 | 161.49 | 16.94 | 59.04 | 10.33 GB |

**首 token 延迟（TTFT）**：非流式下即 prompt_ms ⇒ **1.98 s @185tok / 23.1 s @5337tok / 135.6 s @21897tok**。

**长上下文衰减（实测）**：提示 5,337 → 21,897 token 时，预填 231.4 → 161.5 t/s（-30%），decode 18.40 → 16.94 t/s（-8%）。

### 5.2 --n-cpu-moe 扫描（f16 KV、ub512、185tok 提示 + 128 tok 生成）

| N | 加载 s | 总显存 GB | prompt t/s | decode t/s | ms/tok |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 6.1 | 10.23 | 86.82 | 18.44 | 54.22 |
| 36 | 6.1 | 11.62 | 97.53 | 19.12 | 52.30 |
| 35 | 6.1 | 11.96 | 99.39 | 19.07 | 52.43 |
| 34 | 6.0 | 12.31 | — | — | **超 12GB，拦截跳过** |

原始 CSV：nex35b/bench/scan_f16.csv。**N=40 → N=35（把 5 层专家搬进显存）decode 只从 18.44 涨到 19.07 t/s（+3.4%）**——这条直接否掉了「专家搬运是瓶颈」的假设。

### 5.3 实验总表（原始数据 nex35b/bench/experiments.csv）

| tag | env | KV | N | t | ub | 显存 GB | prompt t/s | decode t/s | ms/tok | decode CPU 核 | prefill CPU 核 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BASE_f16_N40 | — | f16 | 40 | 4 | 512 | 10.22 | 91.60 | 17.97 | 55.65 | 3.59 | 1.25 |
| E6_q8_N40 | — | q8_0 | 40 | 4 | 512 | 7.70 | 91.29 | 17.76 | 56.31 | 3.60 | 1.29 |
| E1_env1 | OFFLOAD_MIN_BATCH=1 | f16 | 40 | 4 | 512 | 10.23 | 78.62 | **5.94** | 168.27 | 0.89 | 0.89 |
| E3_t1 | — | q8_0 | 40 | **1** | 512 | 7.69 | 84.45 | 10.63 | 94.09 | 0.80 | 0.91 |
| E3_t2 | — | q8_0 | 40 | **2** | 512 | 7.69 | 88.88 | 15.00 | 66.66 | 1.71 | 1.08 |
| E3_t8 | — | q8_0 | 40 | **8** | 512 | 7.69 | 92.06 | 18.05 | 55.40 | **7.69** | 1.49 |
| E4_ub1024 | — | q8_0 | 40 | 4 | **1024** | 7.68 | **346.12** | 18.81 | 53.16 | 3.94 | 0.68 |
| E4_ub2048 | — | q8_0 | 40 | 4 | **2048** | 8.08 | **471.52** | 17.56 | 56.96 | 3.96 | 0.51 |

（CPU 核数 = Δ(进程 CPU 时间) / 该阶段耗时，分别在「只解码」（cache_prompt=true）与「只预填」（n_predict=1）两次请求上测量。）

### 5.4 瓶颈定位（三条相互独立的实测证据）

**证据 1 — 线程扫描（E3）**：-t 1→2→4→8 得 10.63 / 15.00 / 17.76 / 18.05 t/s；CPU 占用 0.80 / 1.71 / 3.60 / **7.69 核**。
⇒ **4→8 线程算力翻倍、速度只 +1.6%**：不是算力不足，而是每 token 的串行固定延迟链（实测约 55 ms/token，约等于 40 层 x 1.39 ms/层）。

**证据 2 — 强制 Vulkan 接管小算子（E1）**：设 GGML_OP_OFFLOAD_MIN_BATCH=1 后，CPU 占用从 3.59 掉到 **0.89 核**（证明算子确实搬到 GPU 了），但 decode **5.94 t/s，比基线慢 3.1 倍**（168.27 ms/token）；显存未增加（10.22 → 10.23 GB），Vulkan0 model/compute、KV、RS 四项与基线一字不差。
⇒ Vulkan 在 batch < 32 时拒绝 MUL_MAT_ID 是**合理启发式**；**最终配置应禁用该环境变量**。

**证据 3 — 专家搬显存（5.2 扫描）**：搬 5 层只 +3.4%。
⇒ 瓶颈也不在这条路径。

**对 T4「80~144 t/s 上限」差距的解释（有实测支撑）**：该上界按 DDR4-3467 双通道带宽推算（激活专家约 409 MB/token ÷ 44 GB/s 约 9.3 ms ⇒ 约 107 t/s）。但实测 55 ms/token 只对应等效 **7.4 GB/s**，用掉不到 17% 带宽；同时 CPU 从 3.6 核加到 7.7 核仍不提速。
⇒ 真正的限制是**每 token 约 960 个小算子（40 层 x 8 专家 x 3 矩阵）的串行延迟与调度开销**，不是带宽、也不是核数。

---

## 6. 推测解码实测

### 6.1 MTP draft（仓库自带 mtp-Qwen3.8-35B-A3B-Distill-Q8_0.gguf）
命令模板：
~~~
llama-server.exe -m <35B.gguf> -c 262144 -ctk q8_0 -ctv q8_0 -fa on -t 4 -ngl 99 ^
  --n-cpu-moe 40 --parallel 1 -ctxcp 4 -b 512 -ub 512 --jinja --no-warmup ^
  --spec-type draft-mtp --model-draft C:/aimodels/nex35b/mtp-Qwen3.8-35B-A3B-Distill-Q8_0.gguf ^
  --spec-draft-ngl 99 --spec-draft-n-max <K>
~~~
指标取自响应 timings.draft_n / draft_n_accepted，并与服务器日志 slot print_timing 交叉核对（自然文本提示 153 token，生成 256 token）：

| n-max | decode t/s | ms/token | draft_n | accepted | **接受率** | mean len | 显存 GB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | **18.49** | 54.09 | 270 | 120 | **44.44%** | **1.89** | 10.09 |
| 4 | 13.89 | 71.99 | 470 | 136 | 28.9% | — | 10.23 |
| 8 | 7.68 | 130.17 | 926 | 137 | 14.8% | — | 10.13 |

日志原文（n-max 2）：
~~~
common_speculative_init_result: loading draft model '...mtp-Qwen3.8-35B-A3B-Distill-Q8_0.gguf'
slot print_timing: id  0 | task 6 | draft acceptance = 0.44444 (  120 accepted /   270 generated), mean len = 1.89
~~~

**判定：MTP 在本机不划算。** 最优 n-max=2 相对同提示基线（约 17.8 t/s）仅 **+4%**。原因：draft 自身是同架构 MoE，也要付约 46 ms/token 的同一条 CPU 串行路径；实测每步约 102 ms（draft 约 46 + 目标验证约 56），1.89 tok/步 ⇒ 18.5 t/s，与实测吻合。n-max 增大时接受率暴跌，收益被吃光。
**lead 提出的「验证批 >= 8 走 tiled 快速路径」在 n-max 8 上未见收益**（接受率仅 14.8%，实测反而最慢）。

### 6.2 ngram-mod（无需加载额外模型）
~~~
--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max <K>
~~~

| n-max | decode t/s | ms/token |
| ---: | ---: | ---: |
| 16 | 17.62 | 56.76 |
| 32 | 17.59 | 56.86 |
| 64 | **19.07** | 52.43 |

**判定：最好 +7%**（相对约 17.8 t/s 基线），自然文本上命中率有限。该 build 对 ngram 不输出 acceptance 字段，**接受率未实测**。

---

## 7. 262144 冷预填耗时

**状态：未实测（被 lead 收工指令中止）。以下仅为基于实测锚点的区间外推，不做能力声明。**

已知实测锚点：
- ub512：5,337 tok → 231.37 t/s；21,897 tok → 161.49 t/s（**长上下文衰减 -30% 是实测的**）
- ub2048：5,337 tok → 471.52 t/s（同一提示，是 ub512 的 **2.04 倍**）

| 假设 | 262144 冷预填耗时 |
| :--- | ---: |
| 乐观（ub2048，按短上下文 471.5 t/s 恒定外推） | **约 556 s = 9.3 分钟** |
| 计入已实测衰减（ub512 边际速率 147.2 t/s x 2.04 约 300 t/s） | **约 867 s = 14.5 分钟** |
| 悲观（衰减在 22K→256K 继续恶化） | **大于 15 分钟，可能 20~30 分钟** |

**这三行全部是外推，未实测。** 唯一可直接引用的实测是「21,897 token 冷预填耗时 135.6 s」。
（lead 提供的对照：同机 dense 27B 满血冷预填 4.6~8.8 小时——非本报告实测。）

---
## 8. 失败记录 / 未实测清单

### 8.1 失败与异常（原样记录）

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| aria2c 首次运行 exit 1，无文件落盘 | 本机 PowerShell 是 **5.1**，Set-Content -Encoding utf8NoBOM 枚举不存在 | 改 -Encoding Ascii（内容全 ASCII） |
| 20:49:35 主文件报 SSL/TLS handshake failure | 网络抖动 | aria2c 自动重试，最终校验通过 |
| 冒烟测试报 error: invalid argument: -no-warmup | llama-cli 不认该参数（server 才有） | 移除该参数 |
| --slot-save-path 启动失败 | 目录不存在：error while handling argument "--slot-save-path": not a directory | 预先建目录后正常启动 |
| MTP n-max 8 第一次 LOAD_FAILED | 我把文件名写成 ...Distill.Q8_0.gguf（点），实际是 ...Distill-Q8_0.gguf（连字符） | 修正后重跑成功 |
| 扫描脚本首个 N 值被当成 40363534 | powershell -File 模式下逗号不解析成数组，-NMoe 40,36,35,34 被并成一个值，等价于 --n-cpu-moe 40363534，触发 GGML_ASSERT(tensor_buft_overrides ...) | 改为 -NMoeSpec "40;36;35;34" 在脚本内分割 |
| /tokenize 与首个 /completion 报 JSON 类型错 | PowerShell 5.1 的 Invoke-RestMethod 传 byte[] 请求体的行为问题 | 全部改用 curl.exe --data-binary @file，之后 100% 稳定 |
| 重复提示导致 predicted_n = 1（无 decode 数字） | 模型第一 token 就 EOS | 请求加 ignore_eos: true |

### 8.2 未实测项（明确标注）
- **262144 冷预填真实耗时**（§7 三行全为外推）
- **--slot-save-path 的存档/回读耗时**：只验证了「建目录后可正常启动」，**未做过一次真实 save/load**（lead 提到的 4.5 GiB 约 1.4 s 回读未验证）
- **-ctxcp 4 与默认 32 的内存差异**：未做对照
- **--load-mode none**（消除 mmap 告警）未测
- **ngram-mod 的实际接受率**：该 build 的 timings 不输出该字段
- **GGML_CPU_TILED_MM_FORCE=1**（lead 提的 E3''）：未测
- **--n-cpu-moe 24（E5）**：未测（已有 35/36/40 三点，斜率结论已成立）
- **量化质量 / 困惑度 / 长文本理解质量**：完全未测。本任务只做加载、显存、速度。README 里的 PPL 5.1280、ΔPPL +0.02、0/10 拒答等均为**厂商标称，本报告不背书**
- **256K 长上下文检索质量（needle 类）**：未测
- **mmproj 视觉能力**：文件未下载，未测
- **MTP draft Q4_0 版本**：已下载并校验，但未做加速对比（只测了 Q8_0）

---

## 9. 原始文件索引（全部位于任务写入范围内）

| 路径 | 内容 |
| :--- | :--- |
| C:/本地AI/nex35b/ | 3 个已校验 GGUF |
| C:/本地AI/nex35b/meta/sha256_verify.txt | 独立 sha256 复核结果 |
| C:/本地AI/nex35b/meta/certutil_raw.txt | certutil 原始输出 |
| C:/本地AI/nex35b/meta/hf_apex_tree.json | HF API 权威文件名/大小/LFS oid |
| C:/本地AI/nex35b/meta/gguf_tensors.json | 733 个张量逐个字节数 |
| C:/本地AI/nex35b/meta/gguf_info.py、mtp_info.py | 几何读取脚本 |
| C:/本地AI/nex35b/meta/hf_apex_README.md | 模型卡（厂商标称，仅供参考） |
| C:/本地AI/nex35b/meta/llama_server_help.txt、llama_cli_help.txt | 该 build 的完整参数表 |
| C:/本地AI/nex35b/bench/server_verify.log | **262144 加载验证的 verbose 原始日志** |
| C:/本地AI/nex35b/bench/scan_f16.csv | n-cpu-moe 扫描原始数据 |
| C:/本地AI/nex35b/bench/experiments.csv | 全部实验原始表（含 CPU 核数、buffer 大小） |
| C:/本地AI/nex35b/bench/gpu_samples_full.csv、gpu_samples_smoke.csv、monitor_B.csv | 显存/内存/CPU 逐秒采样 |
| C:/本地AI/nex35b/bench/xresp_*.json、resp_*.json | 每次请求的原始响应（含 timings） |
| C:/本地AI/nex35b/bench/exp_*.log、server_*.log | 各次服务端原始日志 |
| C:/本地AI/nex35b/bench/*.ps1 | 全部测量脚本（可复现） |

---

## 10. 资源纪律遵守记录

| 纪律 | 执行情况 |
| :--- | :--- |
| 一次只跑一个重型进程 | 遵守。全程串行；所有实验脚本内部先 Stop-Process llama-server 再启动 |
| -t 4 | 遵守。除 lead 明确批准的 E3 线程扫描（-t 1/2/8，实验后立即回到 4）外，全部 -t 4 |
| 显存 <= 12 GB | 常规配置 7.68~10.36 GB；脚本内置 12 GB 拦截（N=34 档被自动跳过）。**两次越线已如实记录**：早期 f16+q4_0 KV+N=23 配置推理中达 12.03 GB；N=34 档加载时 12.31 GB（未推理即被拦截） |
| 可用内存 < 2 GB 立即停 | 遵守。全程最低 6,805 MB，从未触发 |
| 只读他人项目 | 遵守。对 D:/aimx（含 llama.cpp 源码与二进制）、D:/NexModels、C:/AI 只读，未写入一字 |
| 产物只写指定路径 | 遵守。全部落在 C:/本地AI/nex35b/ 与本报告 |
| 不许下载新文件 | 遵守。收到指令后立即停止一切联网；任务所需的 3 个 GGUF 早已下载并校验完毕 |
| 不夸大 | 遵守。每条结论标注「实测 / 外推 / 未实测」，厂商标称一律不背书 |

---

## 11. 对 dense 27B 路线可复用的结论

1. **-c 必须显式配 --parallel 1**，并**从日志核对** n_ctx / n_ctx_seq / new slot n_ctx 三个数，不要只看命令行。
2. **Vulkan 在 batch < 32 时把 MoE/大算子留给 CPU**（判据在 ggml-vulkan.cpp 的 offload_op，环境变量 GGML_OP_OFFLOAD_MIN_BATCH 可覆盖）。**不要覆盖它**——实测强制接管后慢 3.1 倍。
3. **-t 加到饱和点以上不会提速**（4→8 线程 CPU 翻倍、速度 +1.6%）：先做线程扫描确认饱和点，别盲目加线程。
4. **-ub 是预填最有效的旋钮**：512→2048 实测 **2.04 倍**，代价是 compute buffer 494→1352.40 MiB（务必盯显存）。
5. **务必显式设 -ctxcp 4**（默认 32）；循环态在日志里叫 llama_memory_recurrent，值得逐行核对。
6. **显存按日志四项精确核算**：Vulkan0 model + KV self + RS + compute，再叠加桌面基线（本机实测 2.87 GB）。
7. **推测解码要先算账**：draft 若与主模型共享同一条慢路径，接受率再高也白搭；本机 MTP 44% 接受率只换来 +4%。
8. **测速必须用 ignore_eos: true**：重复提示会让模型第一 token 就 EOS（predicted_n = 1），直接污染 decode 数字。
9. **该 build 的加载期关键数字只在 -v 下打印**；默认 verbosity 3 看不到 buffer 大小，需要用「-v 加载一次抓数、无 -v 再跑性能」的两段式流程。

---

*报告结束。所有数字均来自本机实测原始日志/CSV/JSON，索引见 §9。*
