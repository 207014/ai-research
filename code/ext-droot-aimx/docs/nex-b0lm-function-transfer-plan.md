# Nex qwen35moe → 小梦 B0LM：函数迁移与能力门禁方案

> 目的：回答“能否把 Nex 的多专家能力极致浓缩到小梦自研模型”时，区分可证明的权重转换、需要函数蒸馏的迁移、以及不能从现有文件推断的部分。原始 Nex GGUF 只读，所有候选必须写入独立目录并经过回归门禁。

## 1. 已核对的 Nex 函数

### 1.1 本地实现的路由顺序

代码位置：

- `C:\aimx\src\llama.cpp\src\llama-graph.cpp` 的 `build_moe_ffn`
- `C:\aimx\src\llama.cpp\src\models\qwen35moe.cpp` 的 `build_layer_ffn`

对每个 MoE 层，`u` 是 post-attention RMSNorm 后的 hidden：

```text
r = W_router u                         # 256 个 router logits
p = softmax(r)
S = top_k(p, k=8)                      # top-k 只改变选择，排名等价于 logits
w_i = p_i / sum(p_j for j in S)         # norm_w=true，再归一化选中权重
E_i(u) = W_down_i [ SiLU(W_gate_i u) * (W_up_i u) ]
y_moe = sum(w_i E_i(u))
y = y_moe + sigmoid(w_sh · u) E_shared(u)
```

`qwen35moe.cpp` 明确传入 `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`、`n_expert=256`、`n_expert_used=8`，因此把 router 平均后再直接使用会同时改变：

1. 选中的专家边界；
2. 选中专家之间的相对权重；
3. 每个 SwiGLU 非线性函数的输出。

### 1.2 本地 GGUF 元数据

`C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf` 的实测值：

| 项 | 值 |
|---|---:|
| 架构 | `qwen35moe` |
| 层数 | 40 |
| hidden | 2048 |
| 路由专家 | 256 |
| 每 token 激活 | 8 |
| routed FFN | 512 |
| shared FFN | 512 |
| full attention 间隔 | 4（10 个 full attention 层） |
| 其余层 | gated delta/recurrent |
| 原生 context | 262144 |
| 词表 | 248320 |

外部交叉证据：官方 `Qwen/Qwen3.5-35B-A3B/config.json` 同样写出 `num_experts=256`、`num_experts_per_tok=8`、`moe_intermediate_size=512`、`full_attention_interval=4`、`hidden_size=2048` 和 `router_aux_loss_coef=0.001`。这能证明 Qwen3.5 家族的公开架构和本地实现一致；Nex 的私有训练日志不在 GGUF 中，不能把 Qwen 的完整训练损失当成 Nex 已证实的事实。

## 2. 专家分工为什么不能靠逐元素平均

稀疏 MoE 的主任务损失通常是 next-token cross entropy。一个 token 的主梯度只经过被选中的专家，router 再接受选择相关梯度；训练时一般还会加负载均衡或 router 稳定项（官方 Qwen 配置暴露了 `router_aux_loss_coef`，Nex 文件本身没有训练日志可核实）。长期训练后，专家函数和 router 一起形成分段函数：

```text
F(u) = sum_{i in Top8(W_router u)} alpha_i(u) E_i(u) + shared(u)
```

`Top8` 使输入空间分成很多路由区域，`E_i` 又包含 SwiGLU 乘法。对任意两个专家 `E_a`、`E_b`，通常不存在一个固定的 `E*=(E_a+E_b)/2` 能在所有输入上满足 `E*(u)=F(u)`：即使权重均值在参数空间距离较小，非线性后的输出也可能相差很大；路由边界附近会出现额外的离散误差。

因此，权重相似度只能用于候选分组；生产资格必须由真实 hidden 上的输出误差、router 概率、任务结果共同决定。专家“擅长数学/代码/中文”等标签要用激活统计和域标注测量，不能从权重行名或文件顺序推断。

## 3. 直接转换的边界

### 3.1 可以直接做

以下操作保持 `qwen35moe` 架构和 tokenizer，不改变模型函数的结构定义：

- 统一或混合量化（F16/BF16→Q4/Q3/APEX/IQ），配合 imatrix；
- mmap、SSD/RAM offload、KV cache、GPU/CPU 层分配；
- 在同一专家数、同一 top-k 下重新编码 GGUF；
- 逐张量量化感知再训练（QAT），然后导出标准 GGUF。

这些操作仍要做量化回归，因为低比特舍入会改变 logits，但不属于把 Nex 能力搬到另一种网络。

### 3.2 需要 runtime 改图或训练的转换

- 共享基座 + 专家低秩残差：`W_i ≈ W_0 + U diag(a_i) V^T`；
- 专家 tensor-train/SVD、分块字典、外盘分页；
- 保留 256 维 router、只把物理专家库压成 N 个，并在运行时依据 map 查找；
- 改变 active experts（8→4/2）。

这些方案可显著减少权重存储或计算，但必须新增 llama.cpp graph/kernel 或在训练中补偿误差。当前实验转换器写入 `.ffn_expert_map.weight` 的 `shared-router` 文件，标准 llama.cpp 没有读取该 tensor 的代码，不能直接接 DSH Desktop；需要 map-aware `build_moe_ffn` 后再实载。

### 3.3 不能直接做

把 256→64/32 后的专家 tensor 改名、把 router 行平均、或者把输出塞入 B0LM，都不能证明能力等价。即使 active 仍为 8，这类操作也改变了路由空间；active 降到 4/2 才会减少每 token 专家算量，能力风险更高。

## 4. 小梦 B0LM 与 Nex 的结构差异

checkpoint：`C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt`

实测 checkpoint `cfg`：

```text
params (tied 后) : 797,086,560
layers          : 26
hidden          : 1920
Q/KV heads      : 16 / 4
FFN             : 5120
norm            : LayerNorm + bias
activation      : GELU dense FFN
position        : learned absolute, block=4096
vocab           : 24000 字符/结构 token
step/epoch      : 200 / 1
main_loss       : 2.3149769306
```

Nex 使用 40 层、2048 hidden、RMSNorm、SwiGLU sparse-MoE + shared expert、gated-delta hybrid、248320 Qwen tokenizer 和 262144 context。词表、embedding 维度、层数、attention/recurrent 结构、归一化、激活和位置编码全不一致。因此：

- Nex embedding/LM head 不能拷贝进 B0LM；
- Nex 的 256 组 gate/up/down 不能按名字映射到 B0LM 的 GELU FFN；
- B0LM checkpoint 只有 200 步，不能作为能力证明或 Nex teacher；
- B0LM 可以作为目标网络骨架或独立 sidecar，不能冒充 `qwen35moe` GGUF。

## 5. Nex→B0LM 的真实迁移路径

这不是权重转换，而是 teacher→student 函数蒸馏。冻结 Nex teacher，用原始文本重新经过各自 tokenizer：

```text
L = a * CE(student, human/verified targets)
  + b * T^2 * KL(p_teacher || p_student)
  + c * hidden_alignment
  + d * logit_cosine_loss
  + lambda * ||Delta_theta||^2
```

其中：

```text
hidden_alignment = sum_l || P_l h_student^l - stopgrad(h_teacher^{pi(l)}) ||_2^2
```

`P_l` 是学习的 1920→2048 投影，`pi(l)` 是层配对；不能把 hidden 直接按维度裁切。不同 tokenizer 时，安全顺序是：

1. 先让 Nex 生成文本，把 teacher 文本按 B0LM 字符 tokenizer 训练 hard targets；
2. 再在 token 边界兼容的位置保存 teacher top-k/logprobs；
3. 需要 soft distribution 时，用 weighted finite-state transducer 把 teacher token 的字符串概率投影到学生 token 前缀；不要按 token id 对齐。

完整 248k logits 体积很大；先记录 top-k logits、teacher 生成文本、router/置信度和难例。`llama.cpp` 已有 logits 读取接口和 `perplexity` logits file，但若需要中间 hidden/router，需要在 graph callback/推理工具增加选定张量的 dump；当前 server `n_probs` 只返回 top-N，不等同于完整分布。

推荐两种 student：

- **dense B0LM student**：先让 797M 网络学 Nex 的输出分布，最容易部署，但会把条件专家能力压到单一函数，必须用域均衡和路由边界样本补足；
- **B0LM-MoE student**：保留 B0LM tokenizer/LayerNorm 等结构，新增少量 routed FFN，蒸馏 teacher 的最终 logits 和域能力；这是重新训练架构，不是转换 Nex tensor。

## 6. 动态权重与持续学习

基础模型保持冻结。交互数据只写外部记忆；通过验证的样本进入 versioned LoRA/adapter，训练目标加入 anchor replay 和 EWC：

```text
L_online = L_distill
         + lambda * sum_i F_i (theta_i - theta_i0)^2
         + mu * CE(replay_anchors)
```

每条样本带 root source、人工/工具/teacher 验证、content hash 和模型版本。模型自生成内容只能是 candidate，不能直接成为训练真值。adapter 采用原子指针切换，发现回归立即回滚；“持续不断学习”应先理解为可验证的增量 adapter 和外部记忆，而不是每轮对 base 权重无门槛覆盖。

## 7. 能力门禁

所有比较使用相同 prompt、token budget、sampling seed，并给出 bootstrap 置信区间。

### 结构与数值

- GGUF 可实际加载，tensor 数量/shape/metadata 一致；
- 无 NaN/Inf；
- 同架构压缩候选：关键 hidden/MoE output cosine ≥ 0.995、relative L2 ≤ 0.05；
- router 概率 KL 研究门 ≤ 0.05、top-k Jaccard ≥ 0.95；
- `shared-router` map 候选必须先通过 map-aware runtime 端到端生成。

### 任务能力

中文、英文、数学、代码、工具调用、长上下文 needle、安全各至少 200 个固定样本；建议生产门：

- token NLL/PPL 相对 teacher 或验证集升幅 ≤ 5%；
- 关键任务平均下降 ≤ 2 个百分点，单个关键任务 ≤ 3 个百分点；
- 代码编译/单测、JSON schema exact success 不下降；
- B0LM 原生 4096 context 不得宣称 Nex 的 262144 长上下文，需另做 RoPE/训练或外部检索评测。

### 资源与速度

记录 RX 6800 XT 的峰值 VRAM、RAM/mmap、CPU、TTFT、prompt tok/s、decode tok/s；文件变小不等于 decode 变快，active 仍为 8 时专家计算量并未按文件缩小比例下降。

## 8. 实施顺序

1. 固定 Nex APEX baseline：输出 logits、答案、显存和速度记录。
2. 同架构路线先做低秩共享基座 + 专家感知量化的隔离候选；禁止覆盖原始 GGUF。
3. B0LM 做 1k→10k→100k teacher-text 蒸馏 smoke，确认 tokenization、loss 和 teacher KL 真正下降，再扩大数据。
4. 只有多域门禁通过，才允许增加 LoRA/online adapter；每次候选都写 manifest、指标和可回滚指针。
