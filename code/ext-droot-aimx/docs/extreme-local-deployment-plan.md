# Nex-N2.5 本地极限部署与小梦融合计划

更新时间：2026-09-27  
硬件基线：RX 6800 XT 16GB、Intel i5-13600K、32GB DDR4、Windows、Vulkan0  
主模型：`C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf`

## 1. 先把理论和本机问题对齐

用户提供的“把参数向量改成结构、生成函数、低秩/张量网络或算子”的理论方向是正确的。它说明了一个关键事实：如果要求几乎无损，就不能只靠把文件换一种进制或再套一层 ZIP；必须降低模型本身的描述复杂度，或者让推理内核直接计算压缩表示。

这条理论对本机有三点实际含义：

1. **当前 APEX GGUF 已经不是普通 FP16 文件。** 它使用 IQ2、Q3、Q4、Q5、Q6 的按张量混合量化和 imatrix 校准。继续对这个已经量化的文件做二次量化，只能作为实验副本，不能当成无损转换。
2. **显存和计算是两个目标。** 权重常驻显存可以通过量化、CPU/RAM/SSD 分层降低；首字延迟要靠前缀缓存、批处理、SSM/注意力内核、推测解码和减少注入 token。把权重放到硬盘不会免费提升速度，冷页会受到 SSD、PCIe 和主存带宽限制。
3. **真正的“生成函数模型”必须在训练阶段约束。** 对已经训练好的 Nex GGUF 做低秩、代数或张量网络分解，若秩降低就已经是有损近似；要保持能力，需要蒸馏/校准/回归，而不是只改文件格式。

“换进制就突破熵下界”“任意 400B 都能无损变成几十 GB”“把 400B 的复杂度全部折叠成一个短种子”不能直接当作工程承诺。它们可以作为训练新架构的研究方向，但不能证明当前 Nex 的权重一定存在这样的短描述。

## 2. 已核实的模型和项目事实

### 2.1 Nex-N2.5-mini 当前 GGUF

使用 llama.cpp 的 GGUF reader 直接读取，不启动模型：

| 项目 | 实测值 |
|---|---:|
| 文件 | `Nex-N2.5-mini-APEX-I-Nano.gguf` |
| 文件大小 | 11,778,429,984 bytes（约 11.78GB） |
| 架构 | `qwen35moe` |
| block 数 | 40 |
| hidden | 2048 |
| attention heads / KV heads | 16 / 2 |
| 专家总数 / 每 token 激活 | 256 / 8 |
| 专家 FFN 宽度 | 512 |
| 共享专家 FFN 宽度 | 512 |
| 词表 | 248,320，Qwen3.5 BPE |
| metadata context | 262,144（不代表 16GB 卡能以该窗口稳定运行） |
| SSM | inner 4096、state 128、group 16、conv 4 |
| 全注意力间隔 | 4 |
| 量化类型 | IQ2_XXS、IQ2_S、Q3_K、Q4_K、Q5_K、Q6_K、少量 F32 |
| tensor 数 | 733 |

按 GGUF 张量形状统计，文件表示约 34.66B 个原始参数元素；专家张量约占 32.21B。量化文件约 10.96GiB，专家部分约 9.56GiB，非专家约 1.40GiB。每 token 只路由 8 个专家，所以“每次计算的参数量”远小于“必须可寻址的权重总量”。这正是显存仍高的原因：路由节省了算力，不会自动删除未激活专家的存储。

这个模型不是 40 层全注意力：metadata 表明 recurrent/SSM 层与每第 4 层的 full-attention 交错，共约 10 个 full-attention 层。它比纯 Transformer 更适合长上下文，但 KV cache 仍会随这 10 层和窗口增长。

当前已验证的稳定启动档：

```text
-ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 32768 -np 1
-b 2048 -ub 512 --load-mode mmap --lazy-mode on
--threads 12 --threads-batch 12
```

当前 DSH 轻量 preset 的首轮系统提示约 21.3K token；在上述档位约 71 秒完成 prompt eval。旧 preset 约 44K token 会超过 32K 物理窗口，因此上下文治理本身就是首字延迟的一部分。

### 2.2 小梦项目真实权重

这次在整个 `C:\AI` 深搜后确认有两套不同的小梦语言模型：

#### MiniLM

```text
C:\AI\通用智能\models\lang_model\lm_ckpt_best.pt
```

大小约 18.25MB，元数据为 `vocab=1010, layers=8, hidden=256, heads=8, ffn=512, block=256`，字符级 tokenizer，标准 `nn.MultiheadAttention`。它是自研小模型，不能承载 Nex 的词表、层权重或 MoE。

#### DN-Growth B0/B2 训练核

```text
C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt
```

通过读取 zip 内 `data.pkl` 元数据确认：

| 项目 | 实测值 |
|---|---:|
| 文件大小 | 9,565,785,735 bytes |
| 模型 state tensor | 316 |
| 去掉 tied embedding 重复后的权重 | 约 797.09M 参数 |
| 架构 | dense decoder，26 层，hidden 1920 |
| 注意力 | GQA-4，16 query heads / 4 KV heads，head dim 120 |
| FFN | 5120 |
| 词表 | 24,000 字符级 |
| 窗口 | 4096 |
| 位置/归一化 | TMRoPE、pre-LN、QK-Norm |
| checkpoint 额外内容 | AdamW optimizer state、训练元数据 |

这个 9.56GB 文件不等于 9.56GB 的纯模型权重，里面还带 optimizer state；纯模型 state 约 3.37GB FP32（去 tied 后约 3.19GB）。它与 Nex 的层数、hidden、FFN、词表、QKV 排列、位置编码、MoE/SSM 结构均不同。

因此：

- `Nex GGUF -> 小梦 B0 state_dict` 不能通过改名或转 dtype 保持能力；
- `小梦 B0 -> Nex GGUF` 也不是格式转换，必须先实现 Nex 同构网络或另写 llama.cpp 架构；
- 仅有 GGUF 时不能恢复原始训练数据、FP16 权重和 teacher logits，蒸馏能力受数据和 teacher 访问限制；
- 小梦 B0 可以作为独立 sidecar、路由器、摘要器、实验 student 或离线蒸馏对象，但目前没有证据证明它能接管真实 Nex 对话。

小梦代码里已有可复用的部件：`memory_persist`、`memory_router`、SQLite/SSD 记忆、`training_inbox`、`checkpoint_mgr`、B0 的 KV cache/滑窗/MTP 接口和 int4 分组量化。`PagedAttentionKV`/`MLAKVIndex` 仍是占位实现，不能直接宣称可用；当前 B0 checkpoint 也没有训练好的 MTP head，不能直接获得推测解码收益。

## 3. 总体架构：Nex 负责语言，小梦负责外部状态和受控学习

```text
DSH Desktop
    │ OpenAI API
    ▼
8082 memory/adapter gateway ── SQLite/FTS5/SSD ── 记忆、摘要、失败轨迹、候选 adapter
    │
    ├── Nex-N2.5-mini GGUF（8083，主语言生成，只读基座）
    ├── 小梦 MiniLM/B0（可选 sidecar：路由/摘要/分类/实验 student）
    └── adapter registry（离线训练后热切换，失败可回滚）
```

主基座保持只读，动态变化先落到外部记忆和 adapter。这样可以利用小梦项目的“记忆、治理、证据、checkpoint、回滚”而不破坏 Nex 的量化权重，也不会把结构化状态冒充成神经网络参数更新。

## 4. 六阶段施工计划

### 阶段 A：运行时基线和显存预算

目标：固定当前稳定档，建立每个档位的显存、主存、TTFT、prompt eval、decode、CPU 峰值记录。

保留三档：

| 档位 | 作用 | 关键策略 |
|---|---|---|
| speed | 最低首字延迟 | 全 MoE GPU、Vulkan、flash attention、KV q4；内存足够时 `load-mode none/lazy off`，否则 mmap/lazy |
| balanced | 给桌面/其他任务留显存 | `--n-cpu-moe N`，只把前 N 层专家放 CPU/RAM，配合 mmap/lazy |
| eco | 最低专用显存 | `--cpu-moe` + mmap 或 RAM；接受 decode 下降 |

不再把批大小调参当主线。`2048/512` 作为当前 DSH 基线，后续只在新增内核、缓存或量化候选时做一次受控对比。

按当前 GGUF 的专家张量尺寸做静态估算，`--n-cpu-moe` 的大致权重驻留为：

| 前 N 层专家放 CPU | CPU/RAM 权重 | GPU 权重 |
|---:|---:|---:|
| 4 | 约 1.30GiB | 约 9.66GiB |
| 8 | 约 2.35GiB | 约 8.61GiB |
| 12 | 约 3.22GiB | 约 7.74GiB |
| 16 | 约 4.00GiB | 约 6.96GiB |
| 40 / `--cpu-moe` | 约 9.56GiB | 约 1.40GiB |

RX 6800 XT 的第一档平衡选择是 `N=8`；如果 GPU 计数仍超过 14GiB，再切 `N=12`；如果 CPU/SSD 传输开始拖垮首字或 decode，退回 `N=4`。`N` 是前 N 个 transformer 层，不是专家数量百分比。

候选启动命令（实验档，不覆盖当前 8083 稳定服务）：

```powershell
# 速度：权重常驻主存，减少 SSD page fault；ctx 先用 64K
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-mixed.ps1 `
  -ModelPath C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf `
  -CpuMoeLayers 0 -StorageMode ram -Context 65536 -Batch 2048 -UBatch 512

# 平衡：N=8，SSD mmap，ctx 131K；显存余量比全 GPU 更大
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-mixed.ps1 `
  -ModelPath C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf `
  -CpuMoeLayers 8 -StorageMode mmap -Context 131072 -Batch 2048 -UBatch 512

# 省显存：全部专家 CPU/RAM/SSD，ctx 262K；只适合后台或长任务
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-mixed.ps1 `
  -ModelPath C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf `
  -CpuMoeLayers -1 -StorageMode mmap -Context 262144 -Batch 2048 -UBatch 512
```

`--fit off` 会让显式上下文超出显存时直接失败；大上下文实验按 N=8/12 留出至少 1.5–2GiB 图和桌面余量，先从 131K 开始。

### 阶段 B：先解决首字和重复计算

1. **系统提示压缩**：DSH preset 只保留必要工具 schema、工作区规则和短 persona；长规则写入网关记忆，按任务召回。
2. **前缀缓存**：固定系统提示和工具描述使用 llama.cpp prompt/KV cache；同一会话不重复 prefill。单槽先把 `--cache-ram` 设为 2048–4096MiB，避免默认 8GiB 长期占用过多主存；缓存只降低后续重复前缀的 prefill，第一次 21K token 仍要计算。
3. **连续会话分块**：历史消息转为摘要 + 精确事实索引，旧消息不再每轮原样回灌；精确数字、路径、命令保留原文。
4. **无额外模型的 n-gram speculative**：利用代码/工具调用/重复系统片段做候选 token，验证失败自动回退普通 decode。当前 llama.cpp 可从 `--spec-type ngram-mod` 开始，候选参数为 `--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64`；它不改变模型能力，接受率和收益以实测为准。
5. **真正的 speculative draft**：后续只选择同 Qwen tokenizer、同 chat template、训练目标对齐的 0.5B–1.5B draft；小梦 B0 因 tokenizer 不一致不能直接作为 token-level draft。

KV 预算可以按当前源码和日志估算：`q4_0` K/V 约 5.625KiB/token，32K/64K/131K/262K 上下文约为 180/360/720/1440MiB，再加约 63MiB 的固定 SSM 状态和图缓冲。相同窗口使用 F16 K/V 大约是 q4 的 3.56 倍。因而 131K 是 balanced 档的现实候选，262K 适合 eco 或长任务专用档；它们不应直接替换当前 DSH 默认值。重复系统前缀的 prompt cache 才能显著降低后续首字，第一次 21K token 仍然需要计算。

### 阶段 C：Nex 专用量化候选

权重源优先级：官方 FP16/BF16 或未量化 HF 权重 > F16 GGUF > 当前 APEX GGUF。只有前两类才能做可靠的重新量化。

候选序列：

```text
当前 APEX IQ2/IQ3 混合（基线）
→ 原始权重 + imatrix 的 IQ3/Q3 混合
→ 原始权重 + imatrix 的 IQ2/Q2 极限档
→ 专家低比特、router/共享专家/embedding 保留较高精度的敏感度混合
```

若只有当前 11.78GB GGUF：

- 不覆盖原文件；
- 只允许复制到 `models\nex\experiments` 后做 `--allow-requantize` 探索；
- 直接从 IQ2/Q3 再压到更低比特会叠加误差，不能称无损；
- llama.cpp 对 `--allow-requantize` 明确警告：从已量化 GGUF 再量化可能严重降低质量；必须把它当作研究副本，不能把结果当作“无损浓缩”；
- 每个候选必须通过中文、代码、数学、工具调用、长上下文和事实一致性门禁，否则删除候选并回退。

显存目标按档位设定，而不是只追求最小文件：

| 目标 | 预期代价 |
|---|---|
| 10–12GB 专用显存 | 当前 APEX/全 GPU，速度优先 |
| 6–9GB | 更激进专家量化或部分 MoE CPU，速度下降 |
| 2–4GB | 大量 CPU/RAM/SSD 分层，首字和 decode 明显变慢 |
| 低于 2GB 且保持同等能力 | 需要重新训练/蒸馏后的新架构，不能靠当前文件直接得到 |

### 阶段 D：结构化浓缩和蒸馏

这才是用户提出的“复杂计算替代巨量重复计算”的真正落点：

1. **专家合并/路由稀疏化**：统计真实语料上的 expert usage 和互信息，尝试把高度相似专家合并；必须重新校准 router，并比较任务回归。
2. **低秩/张量分解**：只对敏感度低的线性层做分块低秩近似；保留高秩残差或 LoRA；秩越低，误差越大，必须蒸馏恢复。
3. **结构化剪枝**：按层、通道、专家做块稀疏，而不是随机删单点；只有在 Vulkan/GGML 有对应稀疏 kernel 时才会同时减少速度和显存。
4. **teacher→student 蒸馏**：用原 Nex 产生 logits/隐藏层/工具轨迹，训练一个同 tokenizer 的小型 dense/MoE student；学生架构可采用 GQA、SSM、共享专家、MTP，但不直接复用小梦的字符词表。
5. **生成函数/算子模型研究**：在 student 训练时加入低秩、张量网络或共享参数约束；先以验证集能力为约束，再看描述长度和推理带宽，不能事后强行把随机权重拟合成短多项式。

验收门槛：与当前 Nex 基线相比，中文/代码/数学/工具调用的加权分数下降不超过 2%；长上下文关键事实召回下降不超过 5%；拒答和格式错误率不恶化；decode 至少达到当前基线的 80%。任何一个门槛失败都保留候选供研究，不切换生产。

### 阶段 E：小梦融合和动态学习

#### 在线路径（秒级、低风险）

- SQLite/WAL/FTS5 保存完整对话和精确事实；
- 语义/词法检索只注入与当前任务相关的片段；
- 保存失败轨迹、工具结果、用户纠正和候选提示；
- 由 memory router 决定写入 L1/L2/L3，设置上限、TTL 和去重；
- 不在线修改 Nex GGUF，避免量化文件损坏和灾难性遗忘。

#### 离线路径（分钟到小时）

```text
记忆/失败轨迹 → 清洗/去重 → teacher 生成目标 → LoRA/IA3/低秩 adapter 训练
→ 对照集/回归集/灾难性遗忘测试 → 候选 checkpoint → 人工或策略门禁
→ 热切换 adapter；失败自动回滚到上一代
```

小梦的 `training_inbox` 和 `checkpoint_mgr` 可作为这条流水线的治理骨架；必须补齐真实评测、候选投产和回滚证据后，才能称为“持续学习”。当前代码中“符号状态更新”不等于 Nex 神经网络权重已经在线改变。

运行时增量建议使用 llama.cpp 的 `--lora`/`--lora-scaled` 适配器接口：基座 GGUF 保持只读，QLoRA/IA3 候选单独保存，评测通过后再切换；多项目可以维护多个 adapter，而不是把每次学习都重新量化整套 Nex。

### 阶段 F：Pro/Max

对 Nex-N2.5-Pro/Max 重复同一流程，但先取得真实的本地权重和 tokenizer：

1. 读取 GGUF metadata、tensor shapes、quant types、expert count/used count、context 和 chat template；
2. 估算总权重、每 token 活跃权重、KV cache 和 16GB 卡的可行分层；
3. 先生成低风险 CPU/RAM/SSD 档，再做同 tokenizer draft；
4. 只有拿到 FP16/BF16 源权重，才做新的 imatrix 量化、专家合并、蒸馏和结构化 student；
5. 没有真实权重时不预设“能部署”或“能无损压缩”，但保留方案和验收脚本。

## 5. 当前执行顺序

1. 保留当前 8083 全 GPU `2048/512` 稳定档和 8082 记忆网关；
2. 将 DSH 固定前缀、工具描述、摘要和精确事实接入 prompt cache/记忆治理；
3. 建立 Nex 量化候选目录和统一回归记录，先从同源 FP16/BF16 权重查找开始；
4. 做 n-gram speculative 和同 tokenizer 小 draft 的单独实验，不把小梦 B0 硬接到 token-level speculative；
5. 把小梦 B0/MiniLM 作为可选 sidecar 做路由、摘要和蒸馏数据生成；
6. 在有稳定 teacher/student 数据后，才做专家合并、低秩分解、结构化 student 和动态 adapter；
7. 最后把同一套工具链复制到 Pro/Max。

## 6. 明确的停止/回退规则

- 任何新 GGUF 先复制，原始 `Nex-N2.5-mini-APEX-I-Nano.gguf` 永不覆盖；
- 任何量化/剪枝/蒸馏候选都必须能回退到当前基线；
- CPU 占用超过用户设定上限或 TTFT/ decode 低于基线 80% 时，退回 GPU-first 档；
- adapter 造成事实、代码或工具调用回归时，只卸载 adapter，不改基座；
- 小梦实验模型质量未经对照集证明时，只做 sidecar，不替换 Nex；
- “数学上存在短描述”只有在实际找到可计算的结构、误差界和基准收益后才升级为工程方案。
