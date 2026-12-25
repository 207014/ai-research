# 小梦 × Nex 本地极限优化融合方案

更新时间：2026-09-27

这份方案把 `C:\AI\xiaomeng成品` 里已经存在的能力接到当前 Nex 本地服务，重点是降低热路径显存/CPU 负担，同时给持续学习留下可回滚的入口。它不把已量化 GGUF 再次量化，也不把未经验证的对话直接写进基础模型。

## 当前结论

### 可以直接复用

| 小梦组件 | 接入位置 | 作用 |
|---|---|---|
| `实现\memory_persist\memory_router.py` | `nex_memory_gateway.py` | 数字、日期、URL、专名等精确事实保留原文；摘要只用于召回提示 |
| `实现\int4_quant.py` | 离线候选流程 | 从 FP16/BF16 权重做分组量化实验、校准和能力门禁 |
| `实现\distiller.py` | 工具/数学层 | 将可验证的重复计算蒸馏为公式或确定性工具，减少模型重复生成 |
| `实现\consolidator.py` | 后台 worker | 回放、压缩、衰减和候选训练调度；不进入首字热路径 |
| `数字神经生长体：DN-Growth\03_持续学习与训练方案.md` | 候选审批 | 来源、验证、回放、shadow、canary、原子切换和回滚规则 |

## 小梦自研语言模型的真实状态

在归档目录中找到一份实际语言模型 checkpoint：

```text
C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt
```

只读读取元数据（`torch.load(map_location='meta', weights_only=True)`）得到：

| 项目 | 实测值 |
|---|---:|
| 参数 | 843,166,560 |
| 层/隐藏/FFN | 26 / 1920 / 5120 |
| 注意力 | 16 Q 头、4 KV 头，GQA-4 |
| 词表 | 24,000，输入和输出 tied |
| 训练步/epoch | 200 / 1 |
| `main_loss` | 2.3149769 |
| checkpoint 字节数 | 9,565,785,735 |

将当前 `实现\lm_model.py` 中的 `B0LM` 放在 `meta` 设备实例化，再逐项比较 checkpoint，316 个 state key 全部存在，shape **0 个不匹配**。因此它是可读取的 B0LM 结构候选；归档说明里“仅兼容 MiniLM”的表述针对旧加载器，不能作为当前 B0LM 的结构结论。

可重复运行只读探针：

```powershell
python C:\aimx\tools\inspect_xiaomeng_b0lm.py
# 需要真实 CPU 短前向时再加 --forward；默认不会触碰 9GB storage pages
```

它值得做一个独立低显存 A/B：tied 权重去重后 FP16 约 1.485 GiB，按小梦分组 INT4 存储约 0.383 GiB（还需少量元数据）；但它只有 200 步训练记录，语言质量和长上下文能力尚未验收，必须保持在候选目录，不能覆盖 Nex Nano。

它不能直接改造成 Nex GGUF：B0LM 与 Nex 的层数、词表、TMRoPE/Qwen3.5-MoE 架构都不同，张量一一映射会失去语义。可行的实验顺序是：

1. 先在 Python/B0LM runtime 直接做结构和生成 smoke；
2. 从 B0LM 原始 FP32 state_dict 生成独立 FP16/INT4 副本，做 PPL、中文/代码/数学和工具调用门禁；
3. 若要接 DSH，优先写一个 OpenAI-compatible B0LM sidecar，作为小模型路由/草稿候选；
4. 若要进入 llama.cpp，需新增 B0LM GGUF 架构和 TMRoPE/GQA kernel 支持，不能把它伪装成 qwen35moe；
5. 更现实的融合方式是用 Nex 作 teacher、B0LM 作 student，做带回放的蒸馏或领域 adapter。

### 不能直接做

1. `Nex-N2.5-mini-APEX-I-Nano.gguf` 已经是混合 IQ/Q 量化。对它运行 `--allow-requantize` 会进行二次量化，质量可能明显下降；新的 Q2/Q3/Q4 方案必须从原始 FP16/BF16 权重生成。
2. 直接把 256 个专家平均合并成 32/16/8 个专家只能作为负控实验。它会破坏专家分工；没有 calibration logits、路由使用率和下游回放结果，不能替换生产模型。
3. `int4_quant.py` 的 state_dict 格式不是 GGUF/Vulkan 原生格式。它只能用于训练侧/离线研究副本，不能把输出文件直接传给 llama-server。
4. 模型自己生成的答案不能作为自己的训练真值。没有真实来源和结果验证的样本只能进候选、反思或负例集合。

## 已落地的融合控制层

新增 [nex_fusion.py](../runtime/nex_fusion.py)：

* `FusionLedger`：SQLite/WAL 记录 episode、根来源、验证状态、模型生成标记、哈希和状态；
* `promote()`：只有 `VERIFIED`、有根来源、非模型自生成的记录才可以晋升为 adapter 训练样本；
* `candidate_training_rows()`：只导出已晋升样本的最小训练字段；
* `AtomicPointer`：用临时文件 + `os.replace` 原子切换模型/adapter 指针，训练失败时保留上一代；
* 只依赖 Python 标准库，不加载模型、不占 GPU、不改变基础 GGUF。

基础自检：

```powershell
python -m py_compile C:\aimx\runtime\nex_fusion.py
```

## 运行时分层

```text
DSH Desktop
  ↓ 8082
nex_memory_gateway
  ├─ SQLite/FTS5：完整历史、精确事实、来源
  ├─ ContextPolicy：只把相关记忆和最近消息注入 prompt
  └─ FusionLedger（旁路）：记录候选，不在热路径训练
  ↓ 8083
llama-server / Vulkan0
  ├─ Nano：只读基础 GGUF
  ├─ prompt/KV cache
  └─ 可选 LoRA adapter（scale=0 可回滚）
```

### 热路径策略

1. 日常档先用 `CpuMoeLayers=0` 或 `4`，避免全专家 CPU；显存不足再用 `8`。
2. 使用 `-ctk q4_0 -ctv q4_0 -fa on`，KV 缓存量化必须配合 Flash Attention。
3. 64K 作为首字速度档，131K 作为长任务档，262K 只在需要时启动；窗口上限大不代表每次请求都填满。
4. DSH 的大系统/工具前缀保持稳定，依靠 prompt cache；时间戳、动态工作区说明和重复 schema 不要每次改变前缀。
5. `nex_memory_gateway` 只注入与当前问题相关的记忆，不把全量 SQLite 内容复制进 KV。

## 离线候选流程

```text
真实用户/工具/环境事件
  → Episode（root_source_ids + verification）
  → memory_router：精确事实进 L3，抽象关系进 L2
  → FusionLedger candidate
  → 多来源/真实结果验证
  → promote
  → 50–100 step smoke
  → 旧能力回放 + 新能力 + 负例 + 长上下文
  → shadow inference
  → 低比例 canary
  → AtomicPointer 原子切换 adapter
```

基础 GGUF 始终只读。任何 candidate 失败都继续使用上一代模型和旧记忆；不要覆盖 `Nex-N2.5-mini-APEX-I-Nano.gguf`。

## 极限压缩的实验顺序

### 1. 先测公开 APEX-I-Micro

保留 Nano 作为质量基线，下载 `MrFuzzihead/Nex-N2.5-mini-APEX-GGUF` 的 APEX-I-Micro，做同一套中文、代码、数学、工具调用、长上下文和 DSH 21K prompt 测试。Micro 如果在能力门禁内通过，优先采用它；这比对 Nano 二次量化安全。

### 2. 再做校准量化

只有拿到原始 FP16/BF16 权重后，才进行：

* 代码/中文/数学/工具调用混合 calibration；
* 每层敏感度统计；
* 专家矩阵按敏感度分配 IQ1/IQ2/IQ3/Q4；
* logits KL、PPL、任务集和路由熵门禁；
* 失败自动回到 Nano 或 Micro。

### 3. 专家结构压缩只做研究候选

先用 calibration 输入统计每个专家的：选择频率、router logits、输出 hidden cosine/MSE、跨域使用率，再尝试 usage-weighted merge 或蒸馏 student expert。直接 mean/maxabs/k-means 权重合并只能作为负控。任何 E32/E16/E8 候选必须经过 llama.cpp 实载、NaN/Inf、KL、PPL、代码/数学/工具调用和长上下文测试。

## Pro/Max 路线

* Pro（512 experts、4096 hidden、60 layers）先验证公开 GGUF 与 Vulkan 支持，再做分层 GPU/RAM/SSD；在 16GB RX 6800 XT 上不能承诺满血速度。
* Max（DeepSeek V4、约 1.6T、1M context）先确认 llama.cpp 是否支持 `deepseek_v4`、压缩注意力、hash-MoE、FP8 专家和 MTP；在支持链路未确认前不要转换或声称可本地满血运行。
* Pro/Max 的“浓缩”优先做 teacher→student 蒸馏和任务专用 adapter。可以让指定任务更强，但“参数减少且通用能力完全不变”必须以冻结评测实测为准。

## 统一门禁

每个候选至少记录：文件大小、峰值 VRAM、RAM、CPU、prompt eval tok/s、decode tok/s、TTFT、P50/P95、DSH 首轮和 cache 命中、中文/英文/数学/代码/工具调用、长上下文 needle、PPL/KL、失败样本和专家使用率。

建议先采用以下切换条件：量化或结构候选能力下降不超过 2 个百分点；adapter 保护集下降不超过 10 个百分点；资源指标必须同时改善；缺任何关键指标则不切生产。
