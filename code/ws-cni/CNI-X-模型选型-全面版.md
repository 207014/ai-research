# CNI-X 模型选型（全面扫描版）

> 扫描时间：2026-10-02 ｜ 扫描范围：约 25 家主要开源机构（DeepSeek / Z.ai / Moonshot / Qwen / Mistral / OpenAI / Google / Meta / NVIDIA / IBM / LiquidAI / Cohere / AI2 / MiniMax / 阶跃 / Inkling 等）+ HuggingFace 全站热度榜 + 社区量化生态（unsloth / bartowski / mradermacher / mudler / peculiar-ragdoll / ISTA-DASLab）
> 硬件：**RX 6800 XT 16 GB（RDNA2/gfx1030，512 GB/s）** + 32 GB DDR4-3600 + i5-13600K ｜ Windows 11
> 项目：D:\智能涌现 的 CNI-X（全 Rust、1297 行规格、事件账本 + CNI IR + WASM 沙箱 + 确定性重放）

---

## 0. 这次扫描相对上一版的三个新发现

1. **North-Mini-Code-1.0（Cohere）**：30B / **3B 激活**、Apache-2.0、**256K 上下文 + 64K 输出**、专门为 agentic coding + 工具调用做多环境 RLVR 训练。**这是 2026 年最贴合你项目形态的模型**。
2. **Xing4.0-29B-A4B**：29B / 4B 激活、**MLA 注意力**、262K（可扩 512K）、SWE-bench V 75.0 / Terminal 57.5。但 4B 激活更慢、Q4 约 17GB 装不下 16GB 显存。
3. **Qwopus-3.6-35B-A3B-Coder**：明确以 **thinking-off + 低 token 浪费** 为目标的 agent 微调，宣称适配 Codex / OpenCode / Claude Code 风格 harness。适合"单任务短循环"，不适合合同设计。

另外确认了一件重要的事：**魔搭（ModelScope）API 本次未返回镜像结果**，而我之前实测 ModelScope 是 31.4 MB/s（HF 直连仅 1.44 MB/s）。下载源需要在安装时重新确认。

---

## 1. 先讲清楚一个硬约束：40 tok/s 和质量是冲突的

你这张卡的有效带宽（Vulkan 实测通常为理论值的 80–85%，约 **410–435 GB/s**）决定了：

```text
tok/s ≈ 有效带宽 ÷ 量化文件体积 × (1 + MTP 加速比)
```

| 量化体积 | 理论上限 | 实际预估 | MTP 后 | 能否过 40 |
|---|---|---|---|---|
| 9.1 GB（IQ2_XXS） | 56 | 45–48 | 52–55 | ✅ |
| 10.9 GB（IQ3_XXS） | 40 | 35–38 | 40–44 | ⚠️ 临界 |
| 11.9 GB（IQ3_S） | 37 | 32–35 | 无 MTP | ❌ |
| 13.1 GB（UD-IQ3_XXS） | 33 | 28–31 | 33–38 | ⚠️ 靠 MTP 勉强 |
| 14.4 GB（I-Mini） | 30 | 26–29 | 30–34 | ❌ |
| 17 GB+ | 25 | 22–24 | — | ❌ 且装不下 |

**结论：想要稳定的 40+ tok/s，你必须选 9–11 GB 的小量化档；想要最好的质量，就得接受 28–35 tok/s。**
CNI-X 是"一次一任务、验证只做一次"的工作流（铁律 9/10），慢一点可以接受，但长上下文 + 工具调用循环里 tok/s 太低会很磨人。**我的建议是：主力 13–14GB 档求质量，验证阶段降级到 10–11GB 档求速度。**

---

## 2. 核心候选（完整对比）

### 🏆 第一梯队：3B 激活 MoE —— 这个项目的甜点区

| 模型 | 规模/激活 | 上下文 | 许可 | 关键分数 | 适配 16GB 的档位 | 预估速度 |
|---|---|---|---|---|---|---|
| **Ornith-1.5-35B-A3B** | 35B / 3B，256专家 | **262K** | **MIT** | Terminal-Bench 2.1 **67.8**｜Claude Code 68.5｜SWE-bench V **~79**｜SWE-bench Pro **59.6** | APEX-MTP **I-Mini 13.4–14.4GB** | 26–34（带 MTP） |
| **North-Mini-Code-1.0** ⭐ | 30B / 3B，128专家 | **256K + 64K输出** | Apache-2.0 | SFT 阶段 SWE-bench V 80.2 pass@10｜Terminal v2 55.1 pass@10；RLVR 再 +3.0 / +7.9 | unsloth **UD-IQ2_XXS 9.11GB**｜**UD-IQ3_S 11.89GB**｜UD-Q3_K_XL 13.36GB | 32–48 |
| **Qwen3.6-35B-A3B** | 35B / 3B | 262K | Apache-2.0 | SWE-bench V **73.4**｜SWE-bench Pro 49.5｜LCB 80.4｜Terminal 52.5 | unsloth **UD-IQ3_XXS 13.1GB** | 28–38（带 MTP） |
| **KAT-Coder-V2.5-Dev**（快手） | 35B / 3B | — | 开源 | Agentic 编码专用 | mudler APEX I-Mini ~13–14GB | 26–34 |
| **Qwen3-Coder-30B-A3B-Instruct** | 30.5B / 3.3B | 256K → 1M | Apache-2.0 | 老牌（8.6M 下载），2026 基准已被超越 | unsloth GGUF | 30–45 |
| **Xing4.0-29B-A4B** | 29B / 4B，**MLA** | 262K → 512K | Apache-2.0 | SWE-bench V **75.0**｜Terminal 2.1 **57.5**｜Claw-Eval 76.55 | Q4 ≈ 17GB（**装不下**） | 22–26 |

### 🥈 第二梯队：稠密模型（能力最强但慢）

| 模型 | 体积档 | 关键分数 | 说明 |
|---|---|---|---|
| **Qwen3.8-27B + MTP 量化** | Dirk UD-Q3_K_XL 12.24GB｜ISTA GSQ-RCO IQ3_XXS-mtp **9.73GB** | SWE-bench Pro **61.7**｜LCB **90.3**｜DeepSWE 42.2 | 推理能力最强；2–3bpw 对 Rust 有精度风险 |
| **Qwen3.6-27B + MTP** | UD-Q3_K_XL 13.77GB（**官方 MTP**） | SWE-bench V **77.2**｜SWE-bench Pro 53.5｜LCB 83.9 | 官方 MTP GGUF，省心 |
| **GLM-4.7-Flash-REAP-23B-A3B** | UD-Q4_K_XL 13.27GB | SWE-bench V 59.2 | MIT + MLA + 202K，唯一 4bit 全进显存 |

### 🥉 第三梯队：Agent 特化 / 快速档

| 模型 | 特点 | 适配档位 | 用途 |
|---|---|---|---|
| **Qwopus-3.6-35B-A3B-Coder-MTP** | thinking-off、低 token 浪费、自述适配 Codex/OpenCode harness；SWE-bench 62.4%（自测，Q5_K_M） | Q3_K_M **15.99GB**（偏大，无 IQ3/IQ4 小档） | agent 短循环 |
| **Tiel-Coder-35B-A3B-MTP** | SWE-bench-Live 12/25（原版 8/25） | UD-IQ3_XXS 13.6GB | 编码特化 |
| **gpt-oss-20b** | 20.9B/3.6B，MXFP4 **11.28GB** + eagle3 草稿 0.86GB | 13GB 总 | 极速档，能力一般 |
| **Ornith-1.5-9B / gemma-4-12B** | 轻量；gemma 有官方 QAT GGUF | 6.9–11.8GB | 补全、批量改名 |

---

## 3. 为什么"3B 激活 MoE"正好是 CNI-X 的答案

| 需求 | 3B-A3B MoE 的表现 | 稠密 27B 的表现 |
|---|---|---|
| **长上下文放规格合同** | 全注意力层仅 10/40 → KV **20KB/token**，128K 上下文 Q8 后仅 **1.3GB** | 64KB/token，128K 需 4.2GB（Q8） |
| **工具调用循环速度** | 每 token 只读 ~1.5GB 权重，不受带宽支配 | 受带宽支配，28–35 tok/s 天花板 |
| **规格遵循** | 同尺寸能力已接近稠密旗舰（SWE-bench V 73–79） | 更强但慢 40% |
| **显存余量** | 13GB 档留出 3GB 给 KV 和缓冲 | 13GB 档几乎贴顶 |

你的 1297 行设计总图 + 项目表 + 铁律，单次任务上下文估算 30–60K tokens。**KV 便宜 + 权重小 = 能把规格全塞进去还能跑得快**，这是 35B-A3B 这一档对 CNI-X 不可替代的原因。

---

## 4. 最终推荐（分场景）

### 🥇 主力：Ornith-1.5-35B-A3B（APEX-MTP I-Mini 13.4–14.4GB）
- **理由**：Terminal-Bench 67.8（比 Qwen3.6-35B 高 15 分）、SWE-bench V ~79、**MIT**、262K、**GGUF 内置 MTP 头**、原生 function call。
- **适配 CNI-X**：它的训练范式（任务生成 + 脚手架构造 + rollout 自改进 RL）与你项目表的 Trace→候选→验证→晋级闭环同源。
- **注意**：14.4GB 装进 16GB 显存后 KV 余量很紧，**建议 64K–96K 上下文起步**，不够就退到 65536。

### 🥇 并列首选（速度/上下文更从容）：North-Mini-Code-1.0（unsloth UD-IQ3_S 11.89GB）
- **理由**：唯一同时满足"3B 激活 + 256K + 工具调用专项训练 + 小量化档齐全"的模型。11.89GB 给 KV 留 4GB，**能稳定跑 128K 上下文**；9.11GB 档可达 40+ tok/s。
- **适配 CNI-X**：专门为"反复读文件→选工具→改代码→跑测试→看报错"优化的训练目标，正好是 CNI-X P1 阶段的日常。
- **注意**：无 MTP，速度全靠小量化档。

### 稳定备胎：Qwen3.6-35B-A3B + MTP（unsloth UD-IQ3_XXS 13.1GB）
生态最成熟（官方 MTP + unsloth 文档 + llama.cpp 主线支持），出问题最好排查。

### 合同冻结专用：Qwen3.8-27B（ISTA GSQ-RCO IQ3_XXS-mtp 9.73GB 或 Dirk UD-Q3_K_XL 12.24GB）
P0-03/04/05 这类"一锤定音"的 schema 决策，推理能力比速度重要。

### 快速档：gpt-oss-20b（MXFP4 11.28GB + eagle3）
用于铁律 13 的批量全局替换、机械性重构。

---

## 5. 明确排除（体积/速度不匹配）

| 模型 | 排除原因 |
|---|---|
| GLM-5 / 5.1 / 5.2 / 5.3 / 5.3-Flash | bf16 306 GB 级 |
| DeepSeek-V4 / V4.1 / V4-Pro / V3.2 | bf16 155–475 GB |
| Kimi-K3 / K2.7-Code / K2.6 | 1T 级 |
| MiniMax-M3 / MiniMax-H3 | bf16 795 GB |
| thinkingmachines/Inkling | bf16 **1774 GB** |
| Xing4.0-29B-A4B 高位量化 | Q4 ≈ 17GB，超 16GB 显存；4B 激活也偏慢 |
| Edge0-35B-A3B-preview | 15 tok/s（专家流式从 SSD 读），太慢 |
| allenai/tmax-27b | Terminal 仅 44.9，比 Qwen3.6-27B（40.5）提升有限 |
| 所有 NVFP4 版本 | 需要 NVIDIA Blackwell |
| 各类 uncensored / abliterated / heretic | 对工程正确性无收益 |

---

## 6. Rust 特化模型（实验性，勿当主力）

| 模型 | 备注 |
|---|---|
| Em-80/Qwen3-coder-REAP-25B-A3B-Rust-GGUF | REAP 剪枝 + Rust 微调，2026-01 |
| MassivDash/Gemma-4-Rust-Coder | 12B，56 likes |
| Mungert/Strand-Rust-Coder-14B-v1 | 14B |

三者下载量都很低、无权威基准，**只适合做补全或单测草稿，不要用于架构级实现**。CNI-X 的正确性靠的是你项目表里的 Verifier + 属性测试 + held-out 基准，不是靠模型"懂 Rust"。

---

## 7. 给 CNI-X 的落地配置

```powershell
# 主力（质量优先，MTP 加速）
llama-server.exe ^
  -m "D:\models\Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf" ^
  -ngl 99 -c 65536 -fa on -np 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp --spec-draft-n-max 2 ^
  --host 127.0.0.1 --port 8080

```

- `-np 1`：AMD Vulkan 必加，否则 DeviceLost（llama.cpp issue #29352）
- `-ngl 99`：全层上 GPU；显存不够再加 `--n-cpu-moe 4`
- `--cache-type-k/v q8_0`：KV 减半，128K 上下文的关键
- 北极星档位（速度优先）：把模型换成 North-Mini-Code UD-IQ2_XXS（9.11GB）+ `-c 131072`

**必须记录模型指纹**（你设计的第 16 章 IPC 要求）：GGUF 的 SHA256 + 采样参数 + spec-type 一起写进 Event，否则 P1-09 的"可重放运行"无法审计。

**采样策略**：合同设计/复杂推理 → 开 thinking，temp 1.0 / top_p 0.95；机械重构/批量改名（铁律 13）→ 关 thinking，temp 0.2–0.3（Qwopus 这类 thinking-off 模型天生适合后者）。

---

## 8. 任务 → 模型 分工

| 任务 | 建议 |
|---|---|
| **P0-03 / P0-04 / P0-05**（冻结事件合同 / IR 合同 / 权限回滚合同） | Qwen3.8-27B 思考模式 或 云端强模型（全局决策，容错空间最小） |
| **P1-01 ~ P1-09**（事件存储、重放、IR 校验、WASM 执行器、Fact/Skill Store、编译验证链） | 🥇 本地 Ornith-1.5 或 North-Mini-Code（实现量大、模式固定、有 cargo 测试兜底） |
| **P2 ~ P4**（生命时钟、目标调度、快照恢复、Trace 聚类、环境适配） | 同上，有确定性回放基准做客观验收 |
| **P5-01**（Neural Runtime 边界） | 强模型定合同 → 本地实现 |
| **P6 视觉/音频适配** | Ornith-1.5 或 Qwen3.8-27B 的 mmproj（llama-server + --mmproj） |
| **铁律 13 的批量全局替换** | gpt-oss-20b 或 Qwopus（thinking-off，快） |

---

## 9. 必须诚实说明的三点

1. **本地模型达不到前沿水平**。CNI-X 的不变量（fencing token、幂等、确定性重放、WASM fuel）"错一行就全盘失效"，本地模型会产出"看起来对、边界错"的实现。你的 Verifier + 属性测试 + held-out 是唯一防线——**这正是你项目表 P1-07/P1-09 已经设计好的东西，用它。**
2. **不要指望模型记住 1297 行**。即使 256K 上下文，每次任务也只喂对应合同段落（P0-03 喂第 6、17.1、18 章），否则注意力稀释、违反"唯一命名"的概率大增。
3. **量化档位直接决定 tok/s**。想 40+ 就用 9–11GB 档；想质量就用 13–14GB 档，接受 28–35 tok/s。这个取舍需要你自己拍板。

---

## 10. 建议的下一步

告诉我你要装哪几个，我按顺序执行：
1. 下载 llama.cpp Vulkan（33MB）
2. 确认下载源（魔搭 API 本次无结果，需重测；备选 hf-mirror 3.1 MB/s、HF 直连 1.44 MB/s）
3. 拉模型 → 起 llama-server → 跑 llama-bench 出**真实 tok/s**
4. 用你项目表的 P0-03 当第一个真实任务做端到端验证
