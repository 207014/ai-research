# Nex 权重改装：底层原理、实验证据与下一阶段方案

更新时间：2026-09-27

## 1. 已确认的模型计算定义

源文件：`C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf`

- `qwen35moe`，40 层，hidden 2048，词表 248,320。
- 256 个 routed experts，每个 token 选择 8 个；每个专家是 SwiGLU：

  `E_i(x) = D_i( SiLU(G_i x) ⊙ (U_i x) )`

- 每层的 MoE 输出是：

  `F(x) = Σ_{i∈Top8(W_r x)} p_i(x) E_i(x) + shared_expert(x)`

- 10 个 full-attention 层和 30 个 recurrent/SSM 层混合；上下文元数据为 262,144。

这不是普通的“256 个矩阵随机并列”。路由器、非线性专家和 recurrent 状态共同定义了模型函数。

## 2. 专家是怎样形成的

训练时模型读入一段 token，预测下一个 token，使用交叉熵计算错误并反向传播。路由器给每个专家打分，只把当前 token 发给 top-8 专家，因此主损失的梯度只更新被选中的专家；负载均衡辅助损失防止所有 token 都挤到同一个专家。

这会自然形成条件分工，但不会产生可依赖的“专家标签”。专家编号可以整体置换，函数不变；每个 SwiGLU 的中间通道也可以同步置换：`G/U` 的行和 `D` 的列一起换，函数仍然相同。因此权重坐标和权重欧氏距离都不能直接当作功能距离。

## 3. 为什么逐元素融合会坏

非线性不满足：

`E((W1 + W2)/2, x) = (E(W1,x) + E(W2,x))/2`

一般不成立。一个专家可能学会加法，另一个学会减法；路由器根据输入在它们之间切换。把两套矩阵平均后得到的是第三个函数，既不能稳定做加法，也不能稳定做减法。

更严格地说，top-k 路由把整个模型变成输入空间上的分段函数；一个固定同宽 SwiGLU 通常没有足够的分支容量表示所有分段。把 256 个专家“无损融成一个固定专家”只有在它们在所有可能 hidden 上几乎相同等特殊条件下才成立。

## 4. 运行时改装和权重压缩已经分开验证

### 恒等映射验证

工具：[make_identity_map.py](C:\aimx\tools\nex_model_converter\make_identity_map.py)

产物：[Nex-N2.5-mini-Shared-E256-identity-map.gguf](C:\aimx\models\nex\experiments\Nex-N2.5-mini-Shared-E256-identity-map.gguf)

这个文件保留原始专家字节，只增加 `blk.N.ffn_expert_map.weight` 和 `nex.expert_storage_count=256`。自定义 Vulkan llama.cpp 加载后，原始算术提示仍输出 `2`，实测约 171.9 prompt tok/s、82.0 decode tok/s。说明“256 逻辑路由 → 物理专家库”的运行时映射没有改变原函数。

### 物理专家减少的失败证据

- E64 shared-router + medoid + Q4：约 5.6 GiB，能加载，约 87 tok/s，但算术输出错误。
- E128 router-probe + medoid + Q4：[Nex-N2.5-mini-Shared-E128-functional-Q4K.gguf](C:\aimx\models\nex\experiments\Nex-N2.5-mini-Shared-E128-functional-Q4K.gguf) 仍不能可靠回答算术。
- E128 使用真实 hidden 聚类后：[Nex-N2.5-mini-Shared-E128-calibrated-Q4K.gguf](C:\aimx\models\nex\experiments\Nex-N2.5-mini-Shared-E128-calibrated-Q4K.gguf) 仍未通过算术门禁。

结论：保留原 router 只能消除“路由器被重写”的误差，不能恢复被合并专家的非线性函数。按真实 hidden 聚类比按 router 行更有依据，但只挑 medoid 仍然丢能力。

## 5. 已完成的真实校准链路

- [capture_nex_hidden.py](C:\aimx\tools\nex_model_converter\capture_nex_hidden.py)：通过 llama C API 导出每层真实 hidden 输入。
- [Nex-N2.5-mini-calibration-hidden.npz](C:\aimx\models\nex\experiments\Nex-N2.5-mini-calibration-hidden.npz)：从中文、数学、代码、工具和长上下文提示采集 694 个 token。
- [build_calibrated_groups.py](C:\aimx\tools\nex_model_converter\build_calibrated_groups.py)：对真实 hidden 上的专家输出做函数签名聚类。
- [convert_nex_moe.py](C:\aimx\tools\nex_model_converter\convert_nex_moe.py)：支持 `functional-kmeans`、显式 `--groups-file` 和 shared-router 物理专家库。

真实 hidden 的 E128 分组统计：各层 medoid 最低余弦约 0.57–0.84，说明不同层的可共享程度差异很大，不能全层强制同一个压缩比例。

## 6. 一次函数拟合实验为什么被拒绝

[fit_group_down.py](C:\aimx\tools\nex_model_converter\fit_group_down.py) 尝试固定 medoid 的 gate/up，只拟合 down 投影来逼近组内路由加权输出。由于当前校准集只有 694 token，而 E128 每个物理组在 top-8 中平均只被激活约 7.7 次，拟合问题严重欠定；报告中的组内相对 MSE 最高达到数千，因此该文件只保留作失败对照，不能量化、不能接 DSH。

这不是“函数拟合方向不存在”，而是校准覆盖和模型容量不够。拟合前必须增加真实序列样本，并对每个路由区域设最低样本数；样本不足的组自动保留独立物理槽。

## 7. 真正可行的改装结构

### 路线 A：同架构 Nex 的共享基座 + 条件残差

保持原 256 路由、top-8、tokenizer 和 40 层 hybrid 主干。对每层专家使用：

`E_i(x) ≈ E_shared(x) + ΔE_i(x)`

其中共享部分保存一套大矩阵，`ΔE_i` 使用按逻辑专家 ID 选择的低秩残差（优先 down/up，敏感层提高 rank）。物理 bank 仍可由 map 索引，但不再把一组专家粗暴替换成一套 medoid。

下一步先在 teacher hidden/专家输出上做加权 SVD 或低秩回归，再改 llama.cpp graph，让物理专家计算共享矩阵并叠加该 ID 的低秩修正。每层根据真实残差自适应决定 rank 和物理槽数量；高差异层保留更多槽，低差异层才共享。

### 路线 B：Nex → 小梦 B0LM 的功能蒸馏

小梦 B0LM checkpoint 位于：

`C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt`

它是 26 层、hidden 1920、24k 字符词表、dense GELU、learned absolute position 的约 797M tied 参数模型；Nex 是 40 层、hidden 2048、248k BPE、hybrid recurrent/attention、SwiGLU MoE。两者没有逐 tensor 对应关系。

因此这条路线必须是 teacher→student 训练：

1. 用 Nex 生成经过验证的文本/工具轨迹，学生按自己的字符 tokenizer 重新编码。
2. 先用 hard CE 学文本行为，再加入稀疏 top-k logits KL。
3. 有条件时加入 hidden-state 投影损失；Nex 的 recurrent 层还要匹配状态轨迹，避免长上下文误差累积。
4. 混入小梦原有语料和已验证工具轨迹，使用 replay 防止遗忘。
5. 只有中文、数学、代码、JSON、工具调用、长序列和原 Nex 回归都过门禁，才导出 B0LM GGUF。

这叫能力迁移/蒸馏，不是把 Nex tensor 改名塞进 B0LM。B0LM 当前 step 约 200 的 checkpoint 也不能直接当成已经具备 Nex 能力的 student。

## 8. 动态持续学习的安全边界

冻结基础 Nex/B0LM，只在线写外部记忆和版本化 LoRA/adapters；每条样本记录来源、teacher/tool 验证状态和内容哈希，候选 adapter 通过 replay 与 EWC 约束后原子切换，可随时回滚。模型自己生成的内容只能是候选，不能自动当作真值覆盖基础权重。

## 9. 下一阶段执行顺序

1. 扩充真实序列校准集，覆盖路由边界和小梦项目语料；按层统计每个专家的激活次数。
2. 实现共享基座 + per-expert 低秩残差的 GGUF tensor 布局和 llama.cpp kernel。
3. 先做 E192/E224 这类自适应物理 bank，只有残差门限通过的专家才共享；高敏感层不硬压到 E64/E128。
4. 逐层状态/输出误差门禁，再做全模型 logit 蒸馏和长上下文回归。
5. 仍不能把任何“文件更小、速度更快”的候选称为能力不降；未过门禁的文件保持隔离，禁止接入 DSH Desktop。
