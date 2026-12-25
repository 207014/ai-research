# 35B 权重源码（Ψ-lang 逆向）

> 把权重当代码读。每个张量都归到一个原语函数下，写清**算什么、用哪些权重、怎么写**。
> 不是模型架构（层数/头数），不是代码架构（forward 函数），是**权重编码了什么规律**。

**覆盖率：911/911 个张量全部归位，未归位 0 个。**

## 一个 token 的完整旅程（源码级）

```
token ──Embed──► e (2048)
                 │  复制成 4 条残差流 R[4,2048]
   ┌─────────────┴──── 40 层主干循环 ─────────────────┐
   │ (PLE层) Engram_PLE: n-gram 查表 → 相关性门 → 注入 │
   │ HC_Mix(attn): 四流各自RMS → 内容门控 → 混成单流   │
   │   ├ GDN 层: delta 快权重 S ← 内容写入; Sᵀq 读出   │
   │   └ Attn 层: QK 回读前缀K/V → OV 写回             │
   │ HC_Combine: R += 2·sigmoid(inject)·out  (≈2.4%)   │
   │ HC_Mix(ffn) → MoE_Router 选8 → MoE_Expert 加工    │
   │              + SharedExpert 公共加工              │
   │ HC_Combine: 写回四流                              │
   └───────────────────────────────────────────────────┘
                 │
        OutputHead: 分流RMS → 门控 → 四流均值
                 │
            Unembed: @Oᵀ → logits → 选词
```

**关键：答案不在当拍这一格里。** Attn 回读整段前缀 K/V、GDN 带着历史状态 S，
所以同一输入在不同状态下必然给出不同结果——这是它不是词库的机制根源。

## 原语清单（逐条：函数 / 权重 / 语义 / 怎么写 / 出处）

### Embed — 词 → 语义向量

- **张量数**：1
- **函数**：`e = E[token]`
- **语义**：查表得语义坐标；近义/跨语言同概念方向相近。注意：输入 emb 与输出 unembed 不绑定。
- **怎么写**：设计几何（同概念共享方向）或写关联；read 透镜用它。
- **出处**：qwen4exp.cpp 输入路径

### Unembed — 向量 → 选词

- **张量数**：1
- **函数**：`logits = h @ Oᵀ`
- **语义**：语义在 output.weight（与 token_embd 不同！）。write 透镜必须用它，用错全是噪声假象。
- **怎么写**：写目标词方向；秩一 W+=(v−Wk)⊗k/(k·k)。
- **出处**：qwen4exp.cpp 输出路径

### HC_Mix — 四流 → 单流（读门）

- **张量数**：246
- **函数**：`xn=RMSNorm(R_c)·γ; lo=SiLU(down@xn/4); gate=up@lo; mixed=mean_c(xn·sigmoid(gate))`
- **语义**：四条残差流各自归一化后按内容门控混成一条，供时序/FFN 分支读。down 的 260 维=256 共享枢纽+4 流特异。
- **怎么写**：compile_hc_control_modes：均值+三差分坐标；分流增益乘进控制矩阵。
- **出处**：qwen4exp.cpp:416-483 build_hc_mix

### HC_Combine — 块输出 → 写回四流

- **张量数**：82
- **函数**：`R' = R + 2·sigmoid(inject)·block_out（同一 out 广播四流）`
- **语义**：inject 实测 −41.7~−2.64 ⇒ 2sigmoid 均值 0.024：块贡献只占 2.4%。这是整前向集成不能大注入的原因。
- **怎么写**：compile_pkm_hc_scatter：四门边缘概率+差分写回，值槽 ±成对。
- **出处**：qwen4exp.cpp:485-513 build_hc_combine

### Attn — 按内容回读前文（关键：答案来自前缀 K/V）

- **张量数**：66
- **函数**：`q,g=wq@cur 交错; q=RMSNorm(q)·γq; IMRoPE 前64维(base 1e7); a=softmax(qkᵀ/√256); out=wo@(a·v)·sigmoid(g)`
- **语义**：16 q 头 GQA8 过 2 kv 头。**这是「同输入不同结果」的来源**：读的是整段前文缓存，不是当拍残差。
- **怎么写**：QK 决定读谁（内容匹配≈单位阵=归纳头）；OV 决定写什么。partial RoPE：非旋转维保内容匹配，旋转维给位置偏置。
- **出处**：qwen4exp.cpp:1078-1153 build_layer_attn

### GDN — 序列快权重（状态即记忆）

- **张量数**：210
- **函数**：`S←S·exp(g)+k⊗β(v−Sᵀk); out=Sᵀq/√128; final=RMSNorm(out)·γ·sigmoid(z); y=ssm_out@final`
- **语义**：32 v 头/16 k 头（v 头 h 用 k 头 h%16），head_dim128，conv 核4。**delta 律=生成律本身**：内容决定写什么、怎么忘。
- **怎么写**：激活匹配写律拟 q/k/v/gate/beta/z；beta=sigmoid(wb)、g=−exp(A_log)·softplus(wa+dt)。写读须错开一拍否则自喂答案。
- **出处**：qwen4exp.cpp:1155-1285; ops.cpp:11295-11490（scale 11373/11481, h%16 11379）

### MoE_Router — 按内容选函数

- **张量数**：41
- **函数**：`scores = W_r @ x; top8 of 256; weights = softmax(top8)`
- **语义**：路由行**并非近正交**（实测行间 cos 均值 0.464/max 0.992）；近正交的是专家 gate（0.004）。两者别混。
- **怎么写**：保 gate_inp 全行空间即可保 top8 选择（实测 352/352 一致）。
- **出处**：qwen4exp.cpp:1287-1341 build_layer_ffn

### MoE_Expert — 知识加工（动态切换码）

- **张量数**：123
- **函数**：`y = down @ (SiLU(gate@x) * (up@x))`
- **语义**：全局满秩 512，但每输入只 firing ~100-200 通道 ⇒ 单输入低秩，per-input 重构 cos 1.0。静态截断丢切换（0.694）。
- **怎么写**：通道分块恒等重排（compile_expert_channel_tiles）；输入侧专属基 Pin_e，发射侧可精确折叠 ≤80 维。
- **出处**：qwen4exp.cpp:1287-1341

### SharedExpert — 所有输入都过的公共加工

- **张量数**：164
- **函数**：`y_sh = down_sh@(SiLU(gate_sh@x)*(up_sh@x)) · sigmoid(gate_inp_sh@x)`
- **语义**：与路由专家并行相加；承担格式/语法 glue（如专家148/141 那类高频枢纽的功能）。
- **怎么写**：同 SwiGLU 写律；门由内容决定。
- **出处**：qwen4exp.cpp:1287-1341

### Indexer — 长上下文里挑关键位置

- **张量数**：44
- **函数**：`score 历史位置 → top_k 选择`
- **语义**：top_k=2048；本次探针长度 487<2048 ⇒ 选择等价因果掩码，看不出策略（须长上下文才验得到）。
- **怎么写**：未验证：需要 >2048 token 的转储。
- **出处**：qwen4exp.cpp indexer 路径

### Engram_PLE — n-gram 模式记忆注入

- **张量数**：6
- **函数**：`查 160M 表得 emb; key/value 投影; gate=sigmoid(sign(s)√|s|), s=key·query; out=h+gated+SiLU(conv(gated))`
- **语义**：内容寻址的统计模式记忆（1.6 亿条）。短事实查询时门几乎全关（0.00~0.11）⇒ 与 MoE 事实知识互补。
- **怎么写**：哈希取值+相关性门控+带历史卷积注入；norm_conv 是分组 norm（每流 2048，不是 8192）。
- **出处**：qwen4exp.cpp build_ple / build_inp_ple

### OutputHead — 末态 → 词表打分

- **张量数**：3
- **函数**：`分流 RMSNorm → down/4 → SiLU → up → sigmoid 门 → 四流均值 → @Oᵀ`
- **语义**：已本地重建并对拍：rel L2 5.8e-8 / 1.08e-7、top5 一致。**只在末层 L39 验证过**，拿 L38 过头只是透镜代理。
- **怎么写**：确定性函数，可直接复算；用它把残差换成 logits 做行为级判据。
- **出处**：qwen4exp.cpp:416-482,636-647

### MTP — 额外预测下下个 token（投机加速）

- **张量数**：6
- **函数**：`嵌入+隐状态 → 额外 token 预测`
- **语义**：blk.40 不算主干；正常词表输出走独立读出。
- **怎么写**：未验证（本轮不涉及生成加速）。
- **出处**：qwen4exp.cpp nextn 路径

## 对账（只用磁盘权重＋当层输入重算，对真实转储）

通过 25 条（rel < 0.05，即 IQ4_XS 量化地板量级）；未通过 0 条；出错 0 条。

| 原语 | 层 | 相对 L2 | 判定 |
|---|---|---|---|
| Attn | 3 | 0.01047 | 通过 |
| Attn | 7 | 0.01295 | 通过 |
| Attn | 11 | 0.01434 | 通过 |
| Attn | 15 | 0.02004 | 通过 |
| Attn | 19 | 0.01954 | 通过 |
| Attn | 23 | 0.01887 | 通过 |
| Attn | 27 | 0.01379 | 通过 |
| Attn | 31 | 0.01345 | 通过 |
| Attn | 35 | 0.01289 | 通过 |
| Attn | 39 | 0.015 | 通过 |
| GDN | 0 | 0.007746 | 通过 |
| GDN | 10 | 0.009302 | 通过 |
| GDN | 20 | 0.01214 | 通过 |
| GDN | 30 | 0.01005 | 通过 |
| GDN | 38 | 0.01031 | 通过 |
| HC_Mix | 0 | 0.01014 | 通过 |
| MoE_Expert | 0 | 0.008253 | 通过 |
| HC_Mix | 10 | 0.003922 | 通过 |
| MoE_Expert | 10 | 0.008636 | 通过 |
| HC_Mix | 20 | 0.003681 | 通过 |
| MoE_Expert | 20 | 0.008743 | 通过 |
| HC_Mix | 30 | 0.004733 | 通过 |
| MoE_Expert | 30 | 0.009543 | 通过 |
| HC_Mix | 38 | 0.00363 | 通过 |
| MoE_Expert | 38 | 0.008455 | 通过 |

### 全部通过：主干四类原语已读通

- Attn 10 层、GDN 5 层、HC_Mix 5 层、MoE_Expert 5 层，共 25 条，rel 0.0036–0.0200（IQ4_XS 量化地板）。
- **GDN 曾因张量取向错误 rel≈1.0**：dump 的 ne 写作 [2048,T,1,1]，但落盘行主序已是 [T,2048]。
  用转储 qkvz 反解真实输入定标：reshape(-1,2048) rel 0.0076 正确；reshape(2048,-1).T rel 1.41 错误
  （范数几乎相同 107.901 vs 107.897，方向全错——典型的取向陷阱，范数对不代表对）。
- MoE 口径：用转储 topk 索引与 swiglu，逐专家 down@swiglu 加权求和，**隔离路由、只验专家函数**。

## 还没读透的（诚实缺口）

- **Indexer**：top_k=2048，现有探针长度 487 < 2048 ⇒ 选择等价因果掩码，**策略未验**，需 >2048 token 转储。
- **MTP（blk.40）**：额外 token 预测，本轮未验（不影响主干读出）。
- **Engram 表内容**：1.6 亿条 n-gram 的**具体条目语义**未逐条译；机制（哈希取值+门控+卷积注入）已读通。
- **GDN 递推的端到端对账**：见上，输入来源待辨明。

## 复用入口（不重造轮子）

- `tmp_psi/mech_weight_forward.py`
- `tools/psi_lang_program.py`
- `tools/psi_lang_compiler.py`
- 账本：`reverse_35b/weight_source_manifest.json`
