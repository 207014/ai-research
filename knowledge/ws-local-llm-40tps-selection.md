---
id: know-ws-local-llm-40tps-selection
title: 16 GB A 卡本地大模型选型口径：桶颈是显存带宽，MoE 与稠密的差距是 4.6 倍不是 2 倍
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 在 RX 6800 XT 16 GB（RDNA2）+32 GB DDR4 + i5-13600K 上选「开发用」本地模型的完整口径：硬指标是 tg128 ≥ 40 tok/s；三条决定性约束（显存 16 GB / Windows ROCm 不支持 6800 XT 故只能走 Vulkan / 稠密模型速度≈带宽÷体积）；实测 MoE 62–76 t/s vs 稠密 27B 16.05 t/s。必开 MTP、必加 `-np 1`。
tags: [本地模型, 选型, moe, vulkan, llama.cpp, mtp, 实测]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/本地大模型选型报告.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/候选模型清单.md
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/实测tok-s报告.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "本地大模型选型报告.md 全文 185 行、实测tok-s报告.md 全文 95 行、候选模型清单.md 110/121 行；三份原文已逐字保留到 code/ws-ops-docs/"
deletion_readiness: partial
what_would_be_lost: "三份原文已逐字保留（code/ws-ops-docs/），核心表已内联；仍会失去 候选模型清单 后 11 行与各仓库的完整下载链接清单。"
salvaged_code:
  - path: code/ws-ops-docs/本地大模型选型报告.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/本地大模型选型报告.md
    source_sha256: eb670d01471a915f148bc5ab35c229afa4ec8ef53bbbe2fcc3f2c58874074db8
    copied_at: 2026-11-02
  - path: code/ws-ops-docs/实测tok-s报告.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/实测tok-s报告.md
    source_sha256: 156f034f759aaaa26f9d20ebd1a08cfbdbb41e4d8c030f6ccdd7a6a094f76cc4
    copied_at: 2026-11-02
  - path: code/ws-ops-docs/候选模型清单.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/候选模型清单.md
    source_sha256: fef041107f2d078516c5045ee7f689f5fd580b3f6eb1fb454f336add95ca9bb1
    copied_at: 2026-11-02
reproduce: |
  【硬指标与判据阈值】`tg128 ≥ 40 tok/s` 为准入线；**为什么是 40**：来自项目的"能力优先、速度下限"设定（`本地大模型选型报告.md:4`），且实测给出可感知代价——16 t/s 时"300 行 Rust 模块要跑 20 分钟以上"（`实测tok-s报告.md:67`），即 40 t/s 是把长结构化输出压到可容忍区间的经验阈值。
  【测量命令（唯一口径）】`llama-bench.exe -m <模型> -ngl 99 -fa 1 -p 512 -n 128 -r 1`；全部 `-ngl 99`（100% 上 GPU，无 CPU 回落），单次重复。
  【推算口径（无实测时的先验）】稠密 ≈ 显存带宽 ÷ 量化体积 × Vulkan 效率（70–85%）；本例 512 GB/s、16 GB 显存、只能走 Vulkan。
  【降级顺序（不达标时按序执行）】① 开 MTP（`--spec-type draft-mtp --spec-draft-n-max 2`）→ ② 换更小量化（IQ3_S / Q3_K_XL）→ ③ 降 `-c` 到 32768 → ④ 确认 `-np 1`（**AMD Vulkan 不加会 DeviceLost**，issue #29352）→ ⑤ 关掉占显存程序。
  【服务命令】见正文代码块（Ornith 首选：`-ngl 99 -c 131072 -fa on -np 1 --cache-type-k/v q8_0 --spec-type draft-mtp`）。
  【原料再生（权重）】权重按 GGUF 名称从 ModelScope 重下（实测 31.4 MB/s，13 GB 约 7 分钟）＞ hf-mirror 3.1 MB/s ＞ HF 直连 1.4 MB/s；`-np 1` 与 MTP 参数必须照抄。
  【失败表现与排查】崩溃 DeviceLost ⇒ 检查 `-np 1`；速度远低于推算 ⇒ ①查是否发生层回落（ngl 与 offload 日志）②`GGML_VISIBLE_DEVICES=0` 排除核显干扰 ③`-fa 0/1` 对照（本例无影响）。

relations:
  - type: reused_in
    target: proj-ws-cni-prompt-kit
    evidence: "实测tok-s报告.md:94「启动后用 CNI-X 项目的 P0-03（冻结 Event Store 事件合同）做第一个真实任务验证」——选型结论直接交给该项目的合同冻结任务"
  - type: led_to
    target: ach-ws-cni-p0-03-local-model-acceptance
    evidence: "实测tok-s报告.md:80-88 给出启动 Ornith 的具体命令与 `-np 1` 约束；P0-03 实测验收报告.md:3-4 记录该服务下模型跑出的读数"
  - type: contradicts
    target: know-ws-local-llm-27b-contract-freeze-advice
    evidence: "实测tok-s报告.md:68 原文「原先"用它做合同冻结"的建议**作废**——稠密 27B 在这张卡上就是慢」；本卡给出替代结论（MoE 首选）"
---

## 结论

**在 16 GB 显存 + 只能走 Vulkan 的 A 卡上，选型的决定变量不是「参数多少」，而是「每 token 要读多少权重」。**

1. **硬指标先定**：能力优先，`tg128`（生成速度）**≥ 40 tok/s** 即达标；判据与测量命令固定：
   ```powershell
   llama-bench.exe -m <模型> -ngl 99 -fa 1 -p 512 -n 128 -r 1
   ```
2. **稠密模型的速度上界 = 显存带宽 ÷ 量化体积**（示例按 512 GB/s、Vulkan 效率 70–85% 推算）：

| 稠密模型量化 | 体积 | 理论极限 | 实际预估 | 判定 |
|---|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_XL | 16.35 GB | 31 t/s | 22–27 t/s | ❌ |
| Qwen3.8-27B UD-IQ4_XS | 13.27 GB | 38.6 t/s | 27–33 t/s | ❌ |
| Qwen3.8-27B UD-Q3_K_XL | 12.24 GB | 41.8 t/s | 29–35 t/s | ❌（临界） |

3. **MoE 的优势是「每 token 只读一小部分权重」**：3B 激活 → 每 token 只读约 1.5 GB，且大部分在显存里，因此**速度不再受带宽支配**。
4. **实测把差距钉死为 4.6 倍**（`实测tok-s报告.md:13-33`，llama.cpp b11344 Vulkan，全部 `-ngl 99` 无 CPU 回落）：

| 模型 | 类型 | 体积 | tg128 生成 | pp512 |
|---|---|---|---|---|
| Ornith-1.5-35B-A3B-APEX-MTP-I-Mini | MoE 35B/3B | 13.37 GiB | **75.56 t/s** | 1301 t/s |
| North-Mini-Code-1.0-UD-IQ3_S | MoE 30B/3B | 11.88 GiB | **74.24 t/s** | 1016 t/s |
| Qwen3.6-35B-A3B-UD-IQ3_XXS | MoE 35B/3B | 13.09 GiB | **62.57 t/s** | 1306 t/s |
| GLM-4.7-Flash-REAP-UD-Q4_K_XL | MoE 23B/3B | 13.26 GiB | 33.78 t/s | 362 t/s |
| Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp | **稠密** 27B | 9.72 GiB | **16.05 t/s** | 276 t/s |

> 稠密 27B 的文件**比 MoE 还小**（9.72 vs 11.9–13.4 GiB），速度却只有 1/4 —— 这直接证伪了「体积小就快」。

## 成立条件与边界

- **成立前提**：Windows + RDNA2。换成 Linux（ROCm 支持 RDNA2）或 N 卡，结论要重算。
- **ROCm 用不了本卡的取证**（`本地大模型选型报告.md:40-44`）：Ollama 官方 Windows ROCm 支持列表只有 RDNA3（7900 XTX/XT、7800/7700/7600 XT），**6800 XT 只出现在 Linux 列表**；llama.cpp 的 ROCm 后端在 RDNA2 上还有 MoE 加载崩溃（#27698）与 ROCm 7.x comgr 段错误（#27275）→ 结论：走 **llama.cpp Vulkan 后端**。
- **Vulkan 在 MTP 上反而占便宜**：社区实测 **MTP 投机解码接受率 Vulkan ~92% vs CUDA 40.7%**（issue #26750）。加速比：稠密 **1.4–2x**，MoE **1.15–1.25x**。
- **必做参数**（`实测tok-s报告.md:92`）：`-np 1` —— **AMD Vulkan 不加会 DeviceLost 崩溃**（llama.cpp issue #29352）。
- **诊断边界**：实测已排除三个疑点——核显干扰（`GGML_VISIBLE_DEVICES=0`，16.05 t/s 不变）、flash-attn（`-fa 0` vs `-fa 1`：16.34 vs 16.05）、层回落 CPU（ngl=99 全在 Vulkan）。故 MoE/稠密差距是**架构本身**的。

## 证据

```powershell
# 实测tok-s报告.md:80-90 原文（Ornith 首选部署命令，含 KV q8 与 MTP）
.\llama-server.exe ^
  -m "D:\bendiAI\Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf" ^
  --mmproj "D:\bendiAI\mmproj-Ornith-1.5-35B.gguf" ^
  -ngl 99 -c 131072 -fa on -np 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp --spec-draft-n-max 2 ^
  --host 127.0.0.1 --port 8080
```

- 不达标时的降级顺序（`本地大模型选型报告.md:166`）：**① 开 MTP → ② 换更小量化（IQ3_S/Q3_K_XL）→ ③ 降 `-c` 到 32768 → ④ 确认 `-np 1` → ⑤ 关掉占显存的程序**。
- 下载速度实测（`:128-137`）：**ModelScope 魔搭 31.4 MB/s**（13 GB 约 7 分钟）≫ hf-mirror 3.1 MB/s ≫ huggingface 直连 1.4 MB/s。
- 量化流派与适用性（`候选模型清单.md:73-84`）：**APEX 专为 MoE 设计**（按张量角色分级 + 边缘层高精度，I-Mini 档 13.38 GB）；**GSQ-RCO** 在 2–3 bpw 保真（Qwen3.8-27B 压到 9.73 GB）；**REAP** 剪专家 -25%（GLM-4.7-Flash 29B→23B，HumanEval 94.5 vs 95.1）；**NVFP4 需 Blackwell（RTX 50 系）**，RDNA2 无硬件支持。

## 反例 / 已被证伪的相关说法

- **「选能力最强的 27B 稠密来做合同冻结」已被实测作废**（`实测tok-s报告.md:68`）：16 t/s 意味着 300 行 Rust 模块要跑 20 分钟以上，不可用。
- HR「体积越小越快」：稠密 27B 比 MoE 更小却慢 4.6 倍（见上表）。
- 「NVFP4 能提速 1.7–2.5x 值得等」：需要 NVIDIA Blackwell 硬件，本机不可用。
- 「加内存能解决」：加 32 GB 可让 80B-A3B Q4（45 GB）跑起来，但它是 3B 激活，仍只有 12–20 tok/s（`本地大模型选型报告.md:172-174`）。