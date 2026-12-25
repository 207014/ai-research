# CNI-X 专用模型选型

> 依据：D:\智能涌现 的《CNI-X 设计总图》（1297 行）、《CNI-X 项目表》（89 行）、《CNI-X 工程铁律》（33 行）
> 生成时间：2026-10-02 ｜ 硬件：RX 6800 XT 16 GB（RDNA2）+ 32 GB DDR4-3600 + i5-13600K ｜ Windows 11

---

## 1. 这个项目对模型的真实要求（不是"写代码"这么简单）

从三份文档里提取出的硬约束：

| 项目特征 | 对模型的要求 |
|---|---|
| **全 Rust 技术栈**：cni-supervisor / cni-runtime / cni-event-store / cni-ir / cni-state / cni-policy / cni-skill / cni-compiler / cni-executor / cni-teacher / cni-world / cni-bench / cni-evaluator / cni-cli 全部 Rust，cni-neural 用 Python | **Rust 系统工程能力**（所有权、trait 边界、错误类型、无 panic 路径） |
| 设计总图 1297 行 + 不变量冻结集合 + 29 个接口/错误/时序章节 | **长上下文**（整套合同要同时在场，估算 30–60K tokens） |
| 工程铁律 2/3/5/6：唯一名称、禁版本后缀、禁同义别名、禁调用处打补丁 | **强指令遵循**，比"聪明"更重要 |
| Event Store：单写者、追加账本、seq 重放、payload_hash、幂等、fencing | 分布式/并发正确性推理 |
| 确定性重放、快照、依赖指纹（第 34 章） | 对确定性的敏感度 |
| WASM Executor：fuel、内存、截止时间、文件/网络能力 | 系统级资源限制实现 |
| Verifier：单元 + 属性 + 模糊 + held-out（P1-07） | 写测试、写不变量属性测试 |
| 铁律 11：子代理产出必须读 diff、检查退出码验收 | **Agentic 工具调用**（编辑文件、跑 cargo、读 diff） |
| 铁律 9/10：WIP=1，一次一任务，验证只做一次 | 单轮高质量交付，不能反复试错 |
| 设计第 5 章：神经输出只能进入"提议/残差"接口；IPC 报文必须带**模型指纹** | 模型是 **Teacher/提议者**，不是本体——非确定性被隔离（这降低了选型风险） |
| 第 12 章 P6：视觉/音频适配器；cni-neural 为独立 Python 进程 | 后续可选多模态（同系模型带 mmproj 即可） |

**结论：要的是「规格遵循 + Rust 系统实现 + 长上下文 + 工具调用 + 40 tok/s」，不是写作、不是闲聊、不是多模态主战场。**

---

## 2. 为什么这类项目特别吃"长上下文 + MoE"

- 每次任务都要带着**设计合同**工作（不是单文件补全）。上下文越长，模型越不容易违反"唯一命名/禁别名"这类全局约束。
- KV 成本差异在 16GB 卡上是决定性的：

| 模型 | 全注意力层 | KV/token（fp16） | 128K 上下文的 KV | Q8 后 |
|---|---|---|---|---|
| **Qwen3.6-35B-A3B / Ornith-1.5-35B-A3B** | 10 / 40 层（其余线性注意力） | **20 KB** | 2.6 GB | **1.3 GB** |
| **Qwen3.8-27B / Qwen3.6-27B**（稠密） | 16 / 64 层 | 64 KB | 8.4 GB | 4.2 GB |
| GLM-4.7-Flash（MLA） | — | 极小 | 很小 | 很小 |

→ **35B-A3B 这一档是本项目的甜点**：3B 激活跑得快 + KV 只占稠密的 1/3，能给你 128K 规格上下文。

---

## 3. 针对 CNI-X 的推荐

### 首选：Ornith-1.5-35B-A3B（APEX-MTP I-Mini）

| 项 | 值 |
|---|---|
| 文件 | Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf（13.4–14.4 GB，按仓库当前 revision） |
| 规模 | 35B 总 / **3B 激活**，256 专家 / 8 激活，40 层，与 Qwen3.6 同架构 |
| 上下文 | **262,144** 原生（YaRN 可扩到 1M） |
| 许可 | **MIT** |
| 能力 | Terminal-Bench 2.1 **67.8**（Qwen3.6-35B 是 52.5）｜Claude Code 68.5（49.2）｜SWE-bench Verified **~79**（73.4）｜SWE-bench Pro **59.6**（49.5） |
| MTP | GGUF 内置 NextN 头（blk.40），直接 --spec-type draft-mtp |
| 工具调用 | 原生输出格式良好的 function call（qwen3_xml / qwen3_coder 解析器） |
| 本机预估 | **40–70 tok/s**（3B 激活 + 全进显存） |

**为什么它最合适 CNI-X**：它训练时用的就是"任务生成 + 脚手架构造 + rollout 自改进"的 RL 循环（和 CNI-X 的 Trace→候选→验证→晋级闭环同源），在 **Terminal-Bench（跑终端、编译、修错）** 上领先同尺寸模型 15 个点——而 CNI-X 的日常就是"改 Rust → cargo 构建 → 读 diff → 验收"。MIT 许可也干净。

### 最稳备选：Qwen3.6-35B-A3B + MTP（unsloth UD-IQ3_XXS 13.1 GB）

生态最成熟：官方 MTP 训练 + unsloth 官方 MTP GGUF + llama.cpp 主线已合并 + 魔搭有镜像 + 文档最全。SWE-bench Verified 73.4 / SWE-bench Pro 49.5 / 262K 上下文 / Apache-2.0。
**如果你更看重"少踩坑"而非极限分数，装这个。**

### 硬骨头专用：Qwen3.8-27B（带 MTP 的量化版）

| 方案 | 文件 | 说明 |
|---|---|---|
| Dirk-Qwen3.8-27B UD-Q3_K_XL | 12.24 GB | Unsloth Dynamic 3.0，**保留 MTP 头** |
| ISTA GSQ-RCO IQ3_XXS-mtp | 9.73 GB | 2–3 bpw 保真更好，带 MTP |

能力最强（SWE-bench Pro 61.7 / LiveCodeBench 90.3）。**适合 P0-03/04/05 这类"冻结合同"的推理密集任务**；但 2–3 bpw 对精度敏感的 Rust 实现有风险，且满速只有 28–35 tok/s（开 MTP 才有望过 40）。

### 特殊场景备选

- **GLM-4.7-Flash-REAP-23B-A3B（UD-Q4_K_XL 13.27 GB，MIT）**：唯一"4-bit 质量 + 整块进 16GB"，MLA 注意力 KV 极小，202K 上下文。编码分数（SWE-bench V 59.2）低于上面几档，但允许 **MIT + 4bit + 超长上下文**同时成立。
- **Rust 特化小模型**（实验性质，下载量都很低，别当主力）：
  MassivDash/Gemma-4-Rust-Coder-12B、Em-80/Qwen3-coder-REAP-25B-A3B-Rust-GGUF、Mungert/Strand-Rust-Coder-14B-v1。
  适合做**补全/单测草稿**，不适合做架构级实现。

---

## 4. 本地与强模型的分工建议（重要）

CNI-X 自己的设计已经把"提议"和"验证"分开了（Teacher 只能提交候选，Verifier/Evaluator 独立）。这个架构正好允许你**混用**：

| 任务 | 建议模型 | 理由 |
|---|---|---|
| **P0-03 / P0-04 / P0-05**（冻结 Event Store 事件合同、IR 合同、权限/回滚合同） | 强模型（云端或本机 Qwen3.8-27B 思考模式） | 这三项是**全局 schema 决策**，一旦冻结后面全部依赖；本地 3-bit 模型在这种"一次定型"的任务上容错空间最小 |
| **P1-01 ~ P1-09**（事件存储、重放、IR 校验器、WASM 执行器、Fact/Skill Store、编译验证链） | **本地 Ornith-1.5 / Qwen3.6-35B-A3B** | 实现量大、模式固定、有 cargo/测试闭环兜底，本地模型的 Terminal-Bench 强项正好对上 |
| **P2 ~ P4**（生命时钟、目标调度、快照恢复、Trace 聚类、环境适配） | 本地模型 | 同上，且有确定性回放基准做客观验收 |
| **P5-01**（Neural Runtime 边界合同） | 强模型定合同 → 本地实现 | 涉及安全边界 |
| **cni-neural / P6 视觉音频适配** | 本地 Ornith-1.5 或 Qwen3.8-27B 的 **mmproj 多模态** | 设计本来就要求它是隔离的 Python 进程，llama-server + mmproj 正合适 |

---

## 5. 落地配置（Windows + Vulkan）

**引擎**：llama.cpp 官方 Windows Vulkan 二进制（llama-b11344-bin-win-vulkan-x64.zip，33 MB）
**下载**：魔搭 31.4 MB/s（13 GB 约 7 分钟）＞ hf-mirror 3.1 ＞ HF 直连 1.4

```powershell
llama-server.exe ^
  -m "D:\models\Ornith-1.5-35B-A3B-APEX-MTP-I-Mini.gguf" ^
  -ngl 99 --n-cpu-moe 8 ^
  -c 131072 -fa on -np 1 ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --spec-type draft-mtp --spec-draft-n-max 2 ^
  --temp 0.7 --top-p 0.8 --top-k 20 ^
  --host 127.0.0.1 --port 8080
```

要点：
- -np 1：AMD Vulkan 必加，否则 DeviceLost 崩溃（llama.cpp issue #29352）
- --n-cpu-moe N：把 N 层专家放 CPU，给 KV 腾显存；先试 0，不够再加
- -c：I-Mini 约 14 GB + Q8 KV，建议 96K–128K 起步；不够就退到 65536
- --cache-type-k/v q8_0：KV 减半，对 128K 规格上下文很关键
- 客户端接 http://127.0.0.1:8080/v1（OpenAI 兼容）→ 接进 DSH / OpenCode / Codex CLI / Cline

**必须记录模型指纹**（设计第 16 章 IPC 明确要求）：把 GGUF 的 SHA256 + 采样参数 + spec-type 配置一起写进 Event/候选记录，否则 P1-09 的"可重放运行"无法审计。
做法：Get-FileHash <gguf> -Algorithm SHA256 的结果存成 model_fingerprint。

**采样策略建议**（对应项目里"提议 vs 机械修改"两种工作模式）：
- 合同设计/复杂推理：开 thinking，temp 1.0 / top_p 0.95
- 机械重构/批量改名（铁律 13 的全局替换）：关 thinking，temp 0.2–0.3

---

## 6. 风险与对冲（照实说）

1. **本地模型不是前沿模型的对手**。CNI-X 的不变量（fencing token、幂等、确定性重放、WASM fuel）属于"错一行就全盘失效"的类型，本地模型可能出现**看起来对、边界错**的实现。
   → 对冲：严格走项目表里的 Verifier + 属性测试 + held-out；把 cargo test 退出码当硬门禁（铁律 11/14 已如此规定）。
2. **不要指望模型记住 1297 行全部细节**。即使 128K 上下文，也要在每次任务提示里只喂**该任务的合同段落**（P0-03 就喂第 6、17.1、18 章），否则注意力会被稀释。
3. **2–3 bpw 量化（9–12 GB 档）质量损失不可忽略**，尤其对 Rust 的所有权/生命周期推理。
   → 首选档位请用 **13–16 GB 的 IQ3_S / UD-Q3_K_XL / I-Mini**，把 8–10 GB 档只当"上下文不够时的备胎"。
4. **推理型模型（Ornith）会先输出思维链**，token 开销大、首字延迟高。
   → 机械任务关 thinking；把"想"留给 P0/P5 的合同类任务。

---

## 7. 明确不推荐（对 CNI-X 而言）

| 模型 | 不推荐原因 |
|---|---|
| Devstral-Small-2-24B | 稠密 24B，本机 18–22 tok/s，SWE-bench 只有 68.0 |
| Qwen3-Coder-Next（80B-A3B） | Q4 ≈ 45 GB 超内存；且本项目不是纯代码补全，Terminal 能力更关键 |
| GLM-5.3-Flash / Qwen3.8-Flash-Next / DeepSeek-V4-Flash | 体积远超 16 GB + 32 GB |
| 所有 NVFP4 版本 | 需要 NVIDIA Blackwell |
| 写作向微调、abliterated/uncensored 系 | 对工程正确性无收益，反而可能伤害指令遵循 |

---

## 8. 一句话总结

**装 Ornith-1.5-35B-A3B-APEX-MTP-I-Mini（MIT、3B 激活、262K、Terminal-Bench 67.8）当主力，
用 Qwen3.6-35B-A3B-MTP（unsloth UD-IQ3_XXS）当最稳备胎，
P0-03/04/05 这类"一锤定音"的合同冻结留给更强的模型。**
