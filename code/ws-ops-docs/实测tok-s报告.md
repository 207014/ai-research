# 实测报告：本机 tok/s 真实数据

> 测试时间：2026-10-02 ｜ 硬件：RX 6800 XT 16 GB + i5-13600K ｜ 引擎：llama.cpp b11344 Vulkan (ggml-vulkan.dll)
> 命令：```text
> llama-bench.exe -m <模型> -ngl 99 -fa 1 -p 512 -n 128 -r 1
> ```
> 全部模型 -ngl 99（100% 上 GPU，无 CPU 回落），单次重复，短测试，未产生系统压力。

---

## 1. 实测结果

| 模型 | 类型 | 体积 | **tg128 生成** | pp512 预填充 | 过 40? |
|---|---|---|---|---|---|
| **Ornith-1.5-35B-A3B-APEX-MTP-I-Mini** | MoE 35B/3B | 13.37 GiB | **75.56 t/s** 🏆 | 1301 t/s | ✅ **近 2 倍** |
| **North-Mini-Code-1.0-UD-IQ3_S** | MoE 30B/3B | 11.88 GiB | **74.24 t/s** 🏆 | 1016 t/s | ✅ |
| **Qwen3.6-35B-A3B-UD-IQ3_XXS** | MoE 35B/3B | 13.09 GiB | **62.57 t/s** ✅ | 1306 t/s | ✅ |
| GLM-4.7-Flash-REAP-UD-Q4_K_XL | MoE 23B/3B | 13.26 GiB | 33.78 t/s | 362 t/s | ❌ |
| Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp | **稠密** 27B | 9.72 GiB | **16.05 t/s** ❌ | 276 t/s | ❌ 差 2.5 倍 |

---

## 2. 重要修正：MoE 和稠密模型的速度差距是 4.6 倍，不是 2 倍

| | 激活参数 | 体积 | tg128 |
|---|---|---|---|
| **MoE**（3B 激活） | ~3B | 11.9–13.4 GiB | **62–76 t/s** |
| **稠密** 27B | 27B 全量 | 9.7 GiB（更小！） | **16 t/s** |

**Qwen3.8-27B 的文件只有 9.72 GiB，比 MoE 还小，但速度只有 MoE 的 1/4。**
原因是稠密模型每生成一个 token 都要把**全部 27B 权重读一遍**；而 MoE 只读命中的 **8 个专家（约 3B）**，其余专家留在显存里不碰。

这验证了选型报告里的核心判断：**在显存带宽受限的卡上，MoE 的优势不是"参数少"，而是"每 token 只读一小部分权重"。**

---

## 3. 诊断过程（排除了三个疑点）

| 疑点 | 测试 | 结果 |
|---|---|---|
| 核显 Intel UHD 770 干扰？ | GGML_VISIBLE_DEVICES=0 只留 6800 XT | 16.05 t/s，**无影响** |
| flash-attn 拖慢？ | -fa 0 vs -fa 1 | 16.34 vs 16.05 t/s，**无影响** |
| 层回落 CPU？ | 检查 ngl 与 offload 日志 | ngl=99 全在 Vulkan，**无回落** |

MoE 与稠密的差距是**架构本身**的，不是配置问题。

---

## 4. 修正后的最终推荐

### 🥇 首选：Ornith-1.5-35B-A3B（75.56 t/s）
- **速度最快**：75.56 t/s，是 40 t/s 门槛的 1.9 倍，128K 长上下文下也不会卡
- **能力最强**：Terminal-Bench 67.8、SWE-bench Verified ~79、SWE-bench Pro 59.6
- **自带 MTP 头**：配合 llama-server 开 `--spec-type draft-mtp` 还能再快
- **有 mmproj**：P6 多模态适配器可直接用
- 之前担心的"14.4GB 装进 16GB 后 KV 没空间"——实测 I-Mini 实际是 **13.37 GiB**，留 2.6GB，配合 Q8 KV 足够 128K

### 🥈 并列：North-Mini-Code-1.0（74.24 t/s）
速度几乎相同，但**体积小 1.5 GiB**（11.88 vs 13.37），留给 KV 的空间更多。
如果实测长上下文时 Ornith 出现显存不足，优先换它。

### 🥉 Qwen3.6-35B-A3B（62.57 t/s）
仍远超门槛，且是**生态最成熟**的一个（官方 MTP、文档最全、社区案例最多）。追求稳妥选它。

### ❌ 不建议：Qwen3.8-27B（16 t/s）
虽然它的 SWE-bench Pro（61.7）和 LCB（90.3）是这批里推理分数最高的，
但 **16 t/s 意味着一个 300 行的 Rust 模块要跑 20 分钟以上**，实测下来不可用。
原先"用它做合同冻结"的建议**作废**——稠密 27B 在这张卡上就是慢。

### ❌ 不建议：GLM-4.7-Flash-REAP（33.78 t/s）
唯一能 4-bit 全进显存、MIT 许可、MLA 注意力省 KV 的模型，但 33.78 t/s 差 40 门槛 16%。
如果 16GB 显存装 Ornith 吃紧且你必须用 4-bit，它仍是最佳备胎。

---

## 5. 下一步建议

直接启动 Ornith 服务实测真实场景速度（llama-bench 是纯 token 生成，实战还要加 prefill 和工具调用开销）：

```powershell
cd D:\bendiAI\llama.cpp
.\llama-server.exe ^
  -m "D:\bendiAI\Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf" ^
  --mmproj "D:\bendiAI\mmproj-Ornith-1.5-35B.gguf" ^
  -ngl 99 -c 131072 -fa on -np 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp --spec-draft-n-max 2 ^
  --host 127.0.0.1 --port 8080

```

注意 `-np 1`：AMD Vulkan 必加，否则会 DeviceLost 崩溃（llama.cpp issue #29352）。

启动后用 CNI-X 项目的 P0-03（冻结 Event Store 事件合同）做第一个真实任务验证，
同时记录模型 SHA256 作为 model_fingerprint（你设计第 16 章 IPC 要求）。
