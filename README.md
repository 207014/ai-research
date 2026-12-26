**中文** ｜ [English](README.en.md)

# ai-research — 自研智能研究合集（权重逆向 / 权重编写 / 计算实验 / agent 工具）

这是一批**从零自研智能系统**的研究记录与代码，按「可还原知识库」的方式组织：每个研究项目一张卡（带 YAML frontmatter 的 Markdown），卡片之间用带类型的边连接，`code/` 放对应的实现与证据文件。**负结果与已证伪的结论原样保留**——被推翻的主张明确标注「已被推翻」，不删除、不粉饰。

> 知识库框架本身（工具契约、方法论文档、通用工程经验）在姊妹仓 **kb-framework**。本仓的 `tools/kb.py`、`SCHEMA.md`、`_templates/` 与该仓同源。

## 研究主线

| 线 | 代表项目卡 | 内容 |
|---|---|---|
| **权重逆向与编写（Ψ-lang）** | `proj-ext-weight-research` | 把神经网络权重当代码读：张量归位、电路提取、零训练组合代数、35B→小模型的能力移植实验。`code/proj-ext-weight-research/` 983 文件 |
| **最小系统对照实验** | `proj-ext-qiongju` | 五个独立自研的最小智能体同题验收，九条口径全不过；16 条实测教训（13 种自适应步长律被否、DML 梯度静默偏差等）。含 4 份自训小权重（共约 19 MB） |
| **连续思维数字生命** | `proj-ext-research` / `proj-ext-research2` / `proj-ext-test` | LifeModel 研究文档库（00–67 号）与独立核验分支；含大量已证伪清单 |
| **细胞种子生命** | `proj-ext-mind-dream` | 细胞种子连续生命：唯一入口、红线合同、10639 拍对账、完整源码与回执 |
| **脑启发运行时** | `proj-ext-xiaomeng2` / `proj-ext-xiaomeng-new` / `proj-ext-xiaomeng-product` | 果蝇蘑菇体先验、证据治理、DN-Growth 设计原文；「分层线性拟合器」等诚实结论 |
| **原生生物候选基底** | `proj-ext-hem` | 嵌合 CNO Runtime：「强杀后能自己恢复」的最小实现，B0 独立复核 18/18 |
| **局部学习** | `proj-ext-local-error` / `proj-ws-continuous-field` / `proj-ws-neuron-lab` | 局部误差场、连续逆熵场、向量细胞群的训练实验与验收脚本 |
| **动力学与涌现** | `proj-ext-negentropy` / `proj-ext-emergence` / `proj-ext-alife` | 单场固定步长动力学、五条原始规则的细胞团簇 |
| **贝叶斯大脑（Brain3）** | `proj-ext-bayesian-brain` / `proj-ws-brain3-research` | 单 checkpoint 连续思想时间线；三类评估高估的负结果 |
| **agent 工具与治理** | `proj-ws-dsh-plugins` / `proj-ws-cni-prompt-kit` / `proj-ext-scratch-cni` | 理论闸门、上下文面板、团队房间插件；CNI-X 合同冻结提示词套件 |
| **语料工具** | `proj-ext-corpus` / `proj-ext-language-corpus` / `proj-ws-zh-corpus` | 语料口径链（筛选→去重→蒸馏→验收）与逐样本生成管线；原料不进库 |
| **本地推理工程** | `proj-ext-local-ai` / `proj-ext-bendi-ai` / `proj-ext-mimo-mxfp4-vulkan` | 本地模型仓的逆向探针与补丁、本地开发助手外壳、Vulkan MoE 分页执行器 |
| **自训权重与语料样本** | `assets/` | `xiaomeng-lm_ckpt_best.pt`（19 MB 自训 checkpoint）、`sm_arith.jsonl`（算术竖式思维链）、`m1_full_v2.jsonl`（指令-回答样本） |

## 快速上手

```bash
# 需要 Python 3.10+，零第三方依赖
python tools/kb.py build          # 重建 index.json / graph.json / INDEX.md
python tools/kb.py validate       # 硬校验（断边/缺证据/契约违规）
python tools/kb.py search --query "写律" --json
python tools/kb.py show --id proj-ext-weight-research --json
python tools/kb.py trace --id exp-ext-qiongju-stepsize-lessons --json
```

无 Python 时直接读 `INDEX.md` 与 `graph.json`。agent 接入顺序：`AGENTS.md` → `SCHEMA.md` → 卡片。

## 发布口径（重要）

- **逆向分析对象为第三方模型权重；本仓不含任何第三方权重文件。** `code/` 里的 `.pt`/`.json` 读数全部是自训小模型或逆向得到的少量参数摘录与测量结果。
- 大体积原料（预训练语料、完整 checkpoint、对话日志、词表文件）**不在本仓**，留在私有库；卡片如实记录它们的规模、哈希与再生成方式。个别卡内标注「未随本仓发布」的引用即指此类。
- `proj-ext-hem` 的完整运行证据树（work/ 约 7400 文件）在私有库，本仓保留代码、文档、回执与独立复核报告。
- 本仓是原知识库的**公开子集**：部分关系边指向未公开的卡片，已裁剪；正文中以「（未公开项目卡）」标注。部分工程经验卡在 kb-framework 仓。
- 所有结论分「实测（日志/回执在盘）」与「文档自述」两类；引用前先看卡内的证据级别与边界条件。
- 发布前对文本做过脱敏与专名改写（用户名/内网地址/云端点等）。`code/` 内历史台账（如 dn-growth 的文档哈希清单）记录的是**原件**指纹；发布副本的实测 SHA256 以各卡 `salvaged_code.source_sha256` 与重建的 `_MANIFEST-sha256.tsv` 为准。

## 许可

- 代码（`tools/`、`code/`）：MIT（见 `LICENSE`）
- 文档与卡片（Markdown、语料样本）：CC BY 4.0（见 `LICENSE-docs`）
- `assets/xiaomeng-lm_ckpt_best.pt` 为自训权重，随代码按 MIT 发布。
