---
id: proj-ext-bendi-ai
references:
  - C:/bendiAI/docs/总计划表.md
  - C:/bendiAI/docs/铁律.md
  - C:/本地AI
  - code/ext-bendi-ai/docs/
title: bendiAI —— 本地开发助手（外壳 + 可换脑子）
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: 只做"买不到的外壳"（记忆/独立验证/治理/身份/上下文），把可替换的"脑子"（本地 Qwen3-4B Q6_K）插在上面；用 D/S/G/C/T/X 编号把设计与施工纪律钉死。3542 个源文件、78 份实验读数、真 git 历史。
tags: [本地AI, 外壳, 可换脑, 独立验证, 记忆, 治理, 上下文]
source_paths:
  - C:/bendiAI
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 14
  notes: "读 README.md 全文、docs/总计划表.md 前 70 行；逐字抢救 README + docs/ 共 12 份并逐个哈希核对原件（12/12 MATCH）。未读 src/（3542 文件）与 reports/（78 份读数）。"
deletion_readiness: keep
what_would_be_lost: "若删掉 C:/bendiAI 会永久失去：(1) src/ 下 3542 个文件的实现（外壳五件套：memory/verify/govern/context + adapter 换脑接口）；(2) reports/ 78 份实验读数；(3) tests/ 19 个测试；(4) tools/ 44 个仪器脚本。已抢救的只有 docs/ 12 份设计与 README，属于设计与纪律层，不含可运行实现。"
salvaged_code:
  - code/ext-bendi-ai/README.md
  - code/ext-bendi-ai/docs/总计划表.md
  - code/ext-bendi-ai/docs/铁律.md
  - code/ext-bendi-ai/docs/来源登记.md
  - code/ext-bendi-ai/docs/D1-集成方式.md
  - code/ext-bendi-ai/docs/D2-独立验证闭环.md
  - code/ext-bendi-ai/docs/D3-记忆接线.md
  - code/ext-bendi-ai/docs/D5-Brain调用策略.md
  - code/ext-bendi-ai/docs/D6-零件脱耦.md
  - code/ext-bendi-ai/docs/D7-无损重编码.md
  - code/ext-bendi-ai/docs/D8-度量与门禁自动化.md
  - code/ext-bendi-ai/docs/D9-换脑接口.md
relations:
  - type: depends_on
    target: know-ext-only-entry-doc-pattern
    evidence: "docs/总计划表.md:1 自称『总项目计划表 v2（最终版 · 唯一权威）』；README.md:71 记『设计方案：docs/总计划表.md（唯一索引；C:/本地AI 侧副本已按铁律 13 删除）』"
  - type: depends_on
    target: know-ext-windows-source-encoding-roundtrip
    evidence: "README.md:67 铁律8 与 docs/总计划表.md:36 铁律11 同写：『写文件一律显式 UTF-8（Windows 上 write_text 会把 \\n 翻成 \\r\\n，清单哈希会差字节）』"
  - type: derived_from
    target: proj-ext-xiaomeng2
    evidence: "docs/总计划表.md:22：『小梦2 是另一条线，只抄零件（S2）；其纪律不约束本项目』——本项目从该线取零件但独立成线"
---

## 一句话

**做外壳，脑子可换。** 外壳（记忆 + 验证 + 治理 + 身份 + 上下文）自己做、当永久资产；脑子（本地 `Qwen3-4B Q6_K`，跑在 18081）是可替换件。

## 为什么是这个定位（可复用的推理，值得抄）

脑子的能力买得到，**外壳买不到**。外壳补的正是脑子的八个天生缺陷——这张表是本项目最有价值的产出之一：

| 脑子的缺陷 | 外壳怎么补 |
|---|---|
| 记不住（上下文有限） | L3 无损库 + 检索 → 等效无限记忆 |
| 会编造 | 独立验证（编译/测试/运行）+ 事实往返门禁 |
| 没有校准的不确定性 | 贝叶斯后验 + 置信度门控 + 弃权 |
| 不知道"该查什么" | Query Rewriting + 图式索引 + 重排序 |
| 不会积累经验 | `experience_store` + 候选→验证→晋升→回滚 |
| 长任务上下文爆炸 | 动态上下文 + 任务分代 |
| 无法自评 | 三道闸（客观结果源） |
| 换个模型就丢记忆 | 记忆库独立于参数 |

**关键推论**：把"记忆/验证/治理"放在参数之外，换脑才不丢积累。这是"外壳优先"的全部理由。

## 红线（11 条，对本机其他项目也适用）

其中与本机环境强相关的几条最值钱：

1. **他人项目一律只读**（`D:/通用智能`、`C:/AI/*`、`D:/aimx`、`D:/NexModels`）
2. **不把机器资源干满**：不改电源/Defender/系统配置；跑重进程前先查内存/显存，**绝不杀用户进程**，单重进程，用完即停
3. **不擅自行动**：任何执行先获批；**不提硬件升级**（已否决）
4. **磁盘为准**：不采信任何"已完成/已通过"的回执，结论必须来自自己跑出的原始输出
5. **读数必带**：分母 / 判别下限 / 零分布形状 / 恒等式核对
6. **负控钉死**：不接受擦边；边界值必须判红
7. **不许为读数好看改东西**；**不许自称做到**（报"完成"必须两栏：已完成带命令+原始输出 / 未完成带卡住原因）
8. **只 commit 不 push**；写文件显式 UTF-8（Windows `\n`→`\r\n` 坑，见下"坑"节）

## 编号规则（把"设计闭合才施工"变成可执行约束）

`D` 设计项 9 个（D1–D9，全闭合才开工）· `S` 施工项 12 个（按依赖顺序，S1 已完成）· `G`/`C` 门禁 13 个（G1–G7 + C1–C6）· `R` 风险验证 6 · `T` 技术引进 60 · `X` **判死项 14** · `V` 收敛验收 6 · `O` 开放项 6。

**`X` 判死项 14 个**说明这条线**把证伪当产出**：试过并判死的方向单独立项、不再回头。这与本知识库 `status: falsified` + `contradicts` 边是同一套思路。

## 结构（实测文件数）

`src/` 3542 · `reports/` 78 · `tools/` 44 · `tests/` 19 · `docs/` 12。外壳五件套在 `src/shell/`：`memory/`（工作/情节/语义/程序/外部 + 仲裁）、`verify/`（三道闸）、`govern/`（候选/晋升/回滚/版本）、`context/`（动态上下文 + 任务分代）；换脑接口在 `src/adapter/`；抄来的零件在 `src/vendor/`（**必须注明来源**）。

git 活跃（最近提交：`ddf76bd 保留优先：触发点上移(83万)＋逐字保留192K＋摘要改用强模型＋spill无损落盘`）。

## 与其他线的关系（别搞混）

- `D:/通用智能`：**另一条线**（最新一代生物脑项目），本项目只抄骨架（S1）
- `C:/AI/*`（含小梦2）：**另一条线**，本项目只抄零件（S2），**其纪律不约束本项目**
- `C:/本地AI`：2026-11-02 时是研究资产（`reports/tools/_diag/spec/patches/archive`），**只读参考**；**2026-12-18 复核：该目录已变成 Qwen4-35B / Qwen3.5-9B 模型仓（95.11 GiB），上述 B0LM 研究目录已不在盘上**（只剩 `code/ext-local-ai` 的 80 文件抢救件；见 `proj-ext-local-ai`）。
- **797M 自研模型：搁置**（训练不起，用户决定）——只当归纳器/试验台，不投入
- 27B 模型**已退役删除 47 GB**（见 O8）

## 坑（原文记录，可复用）

**Windows 上 `write_text` 会把 `\n` 翻成 `\r\n`，导致清单哈希差字节。** 本项目把它写成铁律（README:67 / 总计划表:36）。

> 这条坑我在建本知识库时**独立踩到了同一个**：`.gitattributes` 里写了 `eol=lf`，git 提交时把从老项目逐字复制的 CRLF 原件规范化成 LF，"逐字复制"当场变成假话。修法是 `code/** -text -eol` 并强制重建索引项。⇒ **同一类坑在"AI 外壳"和"知识库归档"两个完全不同的场景里各出现一次**，值得当作本机环境级教训记住。

另一个坑：**中文路径会让 llama.cpp 读不了**（`C:/本地AI` 就是中文路径），故本项目改用全英文 `C:/bendiAI` 从根上避开。⇒ 与本知识库的 `D:\知识库` 是同一个风险类别：**给机器读的路径尽量全 ASCII**。

## 若要继续这条线

先读 `docs/总计划表.md`（唯一权威）与 `docs/铁律.md`（已抢救进 `code/ext-bendi-ai/docs/`），按 S 顺序施工、每步过门禁。**不要东一下西一下。**

## ★ 原理（它为什么这么做 / 机制是什么）

**先立铁律与单一入口，再按 S 阶段施工**：所有状态只写 `docs/总计划表.md`，施工顺序与门禁预登记，**每步独立验证、不合并验收**，并且明确禁止"改一下跑一下"的试错式推进。

## ★ 参考了什么

- **本仓自持文档（唯一权威）**：`C:/bendiAI/docs/总计划表.md`、`C:/bendiAI/docs/铁律.md`，以及 12 份已逐字抢救的 `code/ext-bendi-ai/docs/`（哈希 MATCH）。
- **它的研究资产根（历史）**：`C:/本地AI`（B0LM 的评测与数据工程资产；见 `proj-ext-local-ai` 与 `know-ext-icl-generalization-battery`）。**2026-12-18 复核：原研究资产目录已不在 C:/本地AI 盘上，该处现在是模型服务仓**（proj-ext-local-ai 已按现状重写；旧资产只看 code/ext-local-ai）。
- **编码纪律的同型外部印证**：`C:/本地AI/…` 与本卡都记着同一条 "写文件显式 UTF-8"（Windows 上 `write_text` 会把 `\n` 翻成 `\r\n`）⇒ 与 `know-ext-windows-source-encoding-roundtrip` 互证。
- **外部论文/上游仓库**：**未记录**。