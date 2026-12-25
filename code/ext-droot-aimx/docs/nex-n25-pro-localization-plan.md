# Nex-N2.5-Pro 本地能力优先改装计划

更新时间：2026-09-27

## 目标

把 Nex-N2.5-Pro（产品页给出的基座：Qwen3.5-397B-A17B，MoE）做成可以在本机运行的候选版本，并尽可能保持中文、数学、代码、复杂推理、工具调用和长上下文能力。

“能力保持”由冻结的回放集、教师模型输出和资源指标共同验收。文件变小或能启动不算通过。

## 已知事实

| 项目 | 当前证据 |
|---|---|
| Pro 规格 | 用户提供：397B 总参数、约 17B 每 token 激活、MoE |
| Pro 权重 | 当前本机尚未发现 Pro GGUF/safetensors 或完整 config |
| Nano 运行时 | `qwen35moe` loader 已支持逻辑专家到物理专家映射 |
| Nano 失败对照 | E64/E128 的简单专家合并不能通过基础算术，禁止直接套用到 Pro |
| 模型仓库 | 实际目录为 `D:\aimx`；`C:\aimx` 是指向它的 junction |
| 工作空间 | `D:\NexModels\source`、`baseline`、`converted`、`calibration`、`archive`、`temp` |
| 当前服务 | 8083 GPU 优先 Nano，65536 context；8082 网关，45000 token 会话预算 |

## 不可破坏的约束

1. 官方原始权重或完整基线只读保存，不能被候选覆盖。
2. 没有 Pro 权重时不能伪造转换结果，也不能把 API 蒸馏模型叫做 Pro 本体。
3. 不从已经量化的 GGUF 二次量化生成质量候选；质量候选必须从 FP16/BF16 或官方高精度权重产生。
4. 不把所有专家简单平均，不把 router 保留后直接删除专家函数。
5. 未通过多域门禁的候选只能放在 `converted` 或 `archive`，不能接入 DSH Desktop。
6. 所有删除和移动都保留可恢复的清单或归档；当前失败 Nano 大文件已移入 `D:\NexModels\archive\nano-unused`。

## 阶段一：权重和架构审计

取得 Pro 的官方 GGUF、safetensors 或至少 `config.json`、tokenizer 和权重元数据后，先只读扫描：

- 层数、hidden size、词表、上下文长度；
- 专家总数、每 token 激活数、专家 FFN size；
- router 的 logits、top-k 和负载均衡信息；
- attention/recurrent 层布局、KV heads、RoPE/位置编码；
- dense/shared 参数和 routed 参数的比例；
- 原始文件大小、量化格式和张量命名。

扫描器先输出 JSON，不复制整份权重。只有架构与当前 `qwen35moe` loader 的张量布局确认一致，才使用现有 map-aware runtime；否则先写独立 adapter。

## 阶段二：能力完整基线

至少保留一份完整 Pro 基线：

```text
D:\NexModels\source\pro-original.*
D:\NexModels\baseline\pro-baseline.*
```

记录基线的：

- 中文、英文、数学、代码、软件工程、工具调用和多智能体任务；
- 长上下文 needle、长代码和跨轮记忆；
- logits/KL 或至少确定性输出；
- TTFT、prefill tok/s、decode tok/s、峰值 VRAM/RAM、SSD 读取量。

## 阶段三：先做不改能力的内存方案

在真正改权重前先尝试：

```text
官方 Q4/Q5/Q6
+ mmap
+ GPU 常驻共享层
+ 热专家缓存
+ RAM 预取
+ 冷专家 SSD 保存
+ q4 KV cache + Flash Attention
```

该阶段的目标是得到“能力最高、显存较低”的本地基线。SSD 解决容量，不能替代显存带宽；GPU-first 是默认策略，不能为了省显存无脑把所有专家放 CPU。

## 阶段四：真实权重改装

### 4.1 专家坐标对齐

专家编号和中间通道存在置换对称性。先用 router 方向、校准 hidden 和专家输出做排列对齐，再比较函数；不能直接按专家编号或权重距离聚类。

### 4.2 共享基座和残差

对每层的 gate/up/down 进行加权低秩分解：

```text
E_i(x) ≈ E_shared(x) + ΔE_i(x)
```

共享基座保存跨专家公共方向，`ΔE_i` 保存专家特有方向。残差秩按层和任务域自适应：数学、代码和工具敏感层允许更高秩，重复度高的层使用更低秩。

### 4.3 router 保持条件分支

保留原始 router 和 top-k。物理专家库只存基座和残差分量，运行时仍按逻辑专家 ID 取相应残差。不得把条件专家改成一个固定专家后直接宣称能力不变。

### 4.4 量化顺序

先完成函数重参数化和校准，再分别量化共享基座、router、普通残差和敏感残差。量化候选从原始高精度权重生成，不能从 Nano 的混合低比特 GGUF 再量化。

## 阶段五：运行时和硬盘协同

```text
SSD：完整压缩专家池、冷残差、候选版本
RAM：当前层和下一层预取页
VRAM：共享基座、router、热专家、KV cache
```

运行时需要记录专家命中率和换入延迟，根据真实任务建立热专家缓存。首字速度的主要优化是稳定 system/tool 前缀、复用 prompt/KV cache 和提前预取，不能只靠增加 CPU 线程。

## 阶段六：能力门禁

每个候选必须和完整基线比较：

1. 基础算术和数学证明；
2. 中文理解、摘要、长文档问答；
3. Python/C++/PowerShell 代码和调试；
4. 多步复杂推理；
5. 工具调用和多智能体编排；
6. 长上下文 needle 和跨轮记忆；
7. 负例、罕见专家任务和路由边界；
8. TTFT、prefill、decode、峰值 VRAM/RAM、SSD I/O。

候选只有在核心任务没有明显回退、资源指标确实改善、日志完整时，才允许做 DSH shadow；shadow 和 canary 都通过后才切换默认模型。

## 上下文档位

当前脚本已经改为：

```text
65536：默认 DSH 响应档
131072：长任务档
262144：模型配置允许的极限档
32768：显存紧张应急档
```

启动 262K 模型服务：

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex.ps1 -Context 262144
```

启动 262K 记忆网关：

```powershell
powershell -ExecutionPolicy Bypass -File C:\aimx\scripts\start-nex-memory-gateway.ps1 -TargetTokens 220000
```

默认 64K 服务配合 45K 网关预算，给 DSH 的约 21K system/tool 前缀和输出预留空间。

## 当前状态和下一步

已完成：

- `C:\aimx` 项目搬到 `D:\aimx`，保留兼容 junction；
- C 盘释放约 290 GiB；
- Nano 失败候选移入 `D:\NexModels\archive\nano-unused`；
- 131K Nano 服务和 100K 记忆网关已启动并通过 health 检查；
- 当前 DSH 仍以 Nano 为基础，不接失败压缩候选。

下一步依赖 Pro 的真实权重或完整配置：

1. 只读架构扫描；
2. 流式预算和文件布局；
3. Pro 完整基线；
4. 共享基座/低秩残差转换器；
5. 多域回放和性能门禁；
6. 通过后才接入 DSH。
