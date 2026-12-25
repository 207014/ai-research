# Nex 激活流形/功能压缩：只读最小实验计划

> 本文件是静态计划。本轮不加载模型、不下载模型、不运行大模型、不修改教师 GGUF、不修改 llama.cpp 运行时。目标是明确现有代码能直接支撑的实验、生成物和验收指标。

## 1. 当前可复用文件

| 文件 | 已有能力 | 本轮状态 |
|---|---|---|
| `C:\aimx\tools\nex_model_converter\capture_nex_hidden.py` | 通过现有 C API `llama_set/get_embeddings_layer_inp` 采集每层真实 hidden 输入，写 `layer_000...` 的 `.npz` | 计划使用；不改运行时 |
| `C:\aimx\tools\nex_model_converter\build_calibrated_groups.py` | 对真实 hidden 上的全部 routed SwiGLU 专家计算函数输出，用随机投影签名聚类，输出分组和函数距离 | 计划使用；离线分析 |
| `C:\aimx\tools\nex_model_converter\convert_nex_moe.py` | `--groups-file` 校验分组覆盖，`select/medoid` 保留真实代表专家，`fit-scale` 重构 router，写标准 reduced-router GGUF | 只作为后续候选生成器；本轮不执行 |
| `C:\aimx\tools\nex_model_converter\calibration_prompts_zh.txt` | 中文、数学、代码、工具调用、长上下文等短校准文本 | 作为校准集起点；应另留 held-out 集 |
| `C:\aimx\scripts\bench_nex.py` | OpenAI API 流式 TTFT、总耗时、decode 窗口采样 | 后续硬件 A/B；本轮不执行 |
| `C:\aimx\src\llama.cpp\tools\imatrix` | 生成/合并量化重要性矩阵；量化后可比 PPL/KL | 用于同架构量化路线，不替代函数压缩 |
| `C:\aimx\runtime\nex_fusion.py` | SQLite/WAL、来源/验证/hash、严格 promote、AtomicPointer | 可立即做候选治理；不训练/不改 base |
| `C:\aimx\runtime\nex_memory_gateway.py` | 外部 SQLite/FTS5 记忆与上下文预算 | 可立即作为长上下文外置存储；不是权重学习 |

静态检查时发现当前 `C:\aimx\models` 没有可用 Nex GGUF，因此本轮不产生 `.npz`、groups JSON 或候选 GGUF。

## 2. 最小实验的边界

### 允许做的第一阶段

1. **真实激活流形采样**：对固定校准文本捕获每层实际 layer input hidden；不采集全量历史，不改权重。
2. **函数级分组**：在离线 NumPy 中计算每个专家 `E_i(h)=D_i(SiLU(G_i h) * U_i h)`，对输出签名聚类；每组保存 usage-independent 的代表候选。
3. **函数误差门禁**：在独立 held-out hidden 上比较代表专家与组内原专家的输出 cosine、相对 L2 和 MSE；超过阈值就拒绝该组。
4. **候选格式验证**：未来只在隔离目录生成 standard `qwen35moe` reduced-router 候选；原始 Nano 永不覆盖。

首个压缩目标建议从 256→128 的低风险研究候选开始；E64/E32/E16/E8 不纳入本最小实验。active experts 保持 8，不能把“存储压缩”与“降低每 token 计算”混在一起。

### 本阶段明确不做的事

- 不把 B0LM checkpoint 的 tensor 直接塞入 `qwen35moe`；
- 不把专家逐元素 `mean`/`maxabs` 当能力保持方案；
- 不使用 `shared-router` GGUF 接 DSH：该布局新增 `.ffn_expert_map.weight`，标准 llama.cpp 不读；
- 不把 `fit-scale` 当精确 logsumexp router：它目前只用 router 行方向构造 proxy，未在真实 hidden 上拟合；
- 不把函数签名距离当最终能力证明；最终 logits/任务门禁必须实载候选后才能完成；
- 不做在线权重更新；动态学习先走 FusionLedger + 外部记忆 + 版本化 adapter 治理。

## 3. 后续最小实验步骤（静态可审计）

### 3.1 固定输入和基线

文件：

- `C:\aimx\tools\nex_model_converter\calibration_prompts_zh.txt`
- 新建隔离的 held-out 文本文件（与校准集主题不重复）
- 源模型 SHA256、GGUF metadata dump、推理参数 manifest

约束：

- 校准集覆盖中文、英文、数学、代码、JSON/tool-call、长上下文边界；
- held-out 不能参与分组；
- 保存种子、样本顺序、最大 token 数、模型 hash；
- 同一份固定 prompts 才能比较 teacher 和 candidate。

### 3.2 采集真实 hidden

工具：`capture_nex_hidden.py`

预期命令形态（后续执行时）：

```powershell
python C:\aimx\tools\nex_model_converter\capture_nex_hidden.py `
  --model <Nex-GGUF> `
  --text-file C:\aimx\tools\nex_model_converter\calibration_prompts_zh.txt `
  --output C:\aimx\artifacts\compression\teacher_hidden.npz `
  --max-samples 2048 --batch 256 --gpu-layers 99
```

可验证输出：

- `teacher_hidden.npz`：`layer_000`…`layer_039`；每层二维 `[N, 2048]`、`float16`；
- sidecar JSON：模型路径、文本 hash、总 token 数、每层样本数、seed；
- 每层样本数一致且 `isfinite`；N 不超过设定上限；
- recurrent state 在每条文本前清空，不能把不同文本的状态混进一条样本。

已核对的 C API 语义：`embeddings_layer_inp` 是每层输入 hidden（`llama-cparams.h` 注释为 “extract input embeddings for layer”），不是最终输出；这正适合作为专家函数输入流形。

### 3.3 真实函数签名和分组

工具：`build_calibrated_groups.py`

预期目标：256→128，projection 32，最多 2048 个 hidden 样本。该脚本对每层每个专家计算真实 SwiGLU 输出，再做随机投影和统计量拼接，输出：

```json
{
  "source_experts": 256,
  "target_experts": 128,
  "groups": {"0": [[...], ...]},
  "functional_metrics": {
    "0": {
      "sample_count": 2048,
      "projection_dim": 32,
      "mean_group_mse": 0.0,
      "max_group_mse": 0.0,
      "mean_medoid_cosine": 0.0,
      "min_medoid_cosine": 0.0,
      "group_mse": []
    }
  }
}
```

静态验收：

- 每层恰好 128 组；每组非空；所有 0…255 恰好覆盖一次；
- `functional_metrics` 层数与 router 层数相同；
- 记录每层最大组误差和最小 medoid cosine；
- 研究拒绝线建议先设为 `min_medoid_cosine < 0.95` 或 `max_group_mse > 0.05` 即拒绝该层，阈值需用 held-out 输出误差重新校准；它们不是能力保证。

必须补一个离线 held-out evaluator（可复用该脚本 NumPy 计算，不改 llama.cpp）：在未参与聚类的 hidden 上计算组内所有成员与 medoid 的 `relative L2`、`cosine`、`MSE`，并按原 router 使用频率加权。仅看随机投影 MSE 不足以决定生产资格。

### 3.4 生成隔离候选（后续，不在本轮执行）

工具：`convert_nex_moe.py`

预期参数：

```powershell
python C:\aimx\tools\nex_model_converter\convert_nex_moe.py `
  --input <source-Nano.gguf> `
  --output C:\aimx\artifacts\compression\Nex-E128-functional-F16.gguf `
  --experts 128 `
  --groups-file C:\aimx\artifacts\compression\groups-E128.json `
  --merge select `
  --router-merge fit-scale `
  --layout reduced-router `
  --expert-quant F16
```

格式验收由现有 `_validate_output` 完成：tensor 数量、`qwen35moe.expert_count/used_count`、专家维度、router 维度必须一致。另需手工记录 manifest：源 hash、分组 hash、转换器版本、merge/router/layout、候选 hash。

`select`/`medoid` 只保留组内完整训练专家函数，不执行逐元素平均；这降低了非线性破坏，但仍改变了多专家函数库，必须经过下一节端到端门禁。

## 4. 能力/功能门禁

### 4.1 离线函数门禁（无需跑候选模型即可先做）

在 held-out hidden 上按层统计：

- 代表专家与每个成员的 cosine：研究门 `>=0.995`；
- relative L2：研究门 `<=0.05`；
- MSE、最大误差分位数（P50/P95/P99）；
- 组内使用频率加权误差，避免低频异常专家掩盖高频专家；
- 按中文/英文/数学/代码/工具域分别统计，检查是否某一域单独恶化。

这些是专家函数门，不是最终语言能力门。

### 4.2 Router 门禁（现有工具尚未完整提供）

需要在相同 hidden 上保存 teacher `router logits/prob/top8`，再对 candidate 比较：

- full probability KL/JS；
- top-8 Jaccard、group recall；
- selected mass 差值；
- 每层 load entropy、最大负载专家比例；
- 路由边界样本的选择翻转率。

`capture_nex_hidden.py` 只捕获 layer inputs；它没有 router logits/top-k，也没有 teacher 真实 usage。故该门禁必须标为“待补采集”，在补齐前不能宣称功能等价。

### 4.3 端到端门禁（需要后续实载，不在本轮）

- candidate llama-server 实际加载、无 NaN/Inf；
- 同 prompt/token budget/seed 的 logits KL、NLL/PPL；
- 中文、英文、数学、代码、JSON/tool-call、长上下文 needle；
- 关键任务平均下降 <=2pp，单任务 <=3pp；代码编译/单测和 JSON exact success 不下降；
- RX 6800 XT 峰值 VRAM、RAM/mmap、CPU、TTFT、prompt tok/s、decode tok/s。

active=8 时，专家存储减半不等于每 token 计算减半；速度门禁必须单独实测。

## 5. 动态学习可立即/不可立即的部分

### 立即可用（不改教师权重）

- `nex_fusion.py` 记录 episode 来源、验证状态、content hash；模型生成内容不能直接 promote；
- `AtomicPointer` 做候选 adapter/model 的原子切换和回滚；
- `nex_memory_gateway.py` 将精确事实和旧上下文放到 SQLite/FTS5，减少系统提示/KV 压力；
- 训练前用 manifest 固定 teacher hash、dataset hash、calibration/held-out 分割。

### 当前不能宣称已实现

- 没有 adapter trainer、EWC/replay 优化器、teacher logits 采集流水线；
- 没有 Qwen tokenizer→B0LM 字符 tokenizer 的精确 soft-label 对齐；
- 没有标准 llama.cpp 对 `shared-router` map 的执行支持；
- 没有端到端自动拒绝阈值：`functional_metrics` 目前只写入 manifest，不阻止坏分组转换；
- 没有证明压缩后通用能力不降。

## 6. 结果目录和只读纪律

后续所有生成物建议放：

```text
C:\aimx\artifacts\compression\
  baseline-manifest.json
  teacher_hidden.npz
  teacher_hidden.npz.json
  groups-E128.json
  Nex-E128-functional-F16.gguf.partial / .manifest.json
  heldout-function-metrics.json
  endpoint-regression.json
```

禁止写入：

- `C:\aimx\models\nex\Nex-N2.5-mini-APEX-I-Nano.gguf`；
- `C:\aimx\src\llama.cpp\` 运行时源码；
- DSH Desktop 当前生产模型指针。

只有结构、离线函数、router、任务和资源五类门禁全部有记录，才允许让 FusionLedger `promote()` 候选 adapter；本轮不进入 promote。
