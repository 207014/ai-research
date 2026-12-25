---
id: proj-ws-zh-corpus
title: zh-corpus：中文口语交流语料生产规范与流水线（SPEC 462 行 + 6 个 mjs 工具）
type: project
status: paused
created: 2026-11-01
updated: 2026-11-01
summary: 一套为「让模型学会中文口语交流」而写的语料生产规范与流水线：SPEC 462 行给出唯一目标、价值排序（语言交流能力 > 知识，流畅度 > 语感 > 多轮行为 > 口语差异 > 多样性）、七类命中即废稿的硬禁止清单；配套 normalize/validate/expand/pack/merge/report 等 mjs 脚本与 data/real/out/snapshots 目录。336 文件 / 72 MB。
tags: [语料, 中文, 规范, 数据生产, 验收]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/zh-corpus
confidence: medium
unread: false
material_only: true
extraction:
  read_level: partial
  files_read: 1
  notes: "zh-corpus/SPEC.md 读前 45/462 行（唯一目标、价值排序表、七类废稿前 6 条）；normalize/validate/expand/pack 四个 mjs 已逐字保留未读；data/real/out/snapshots/cards 五个目录只做计数"
deletion_readiness: keep
what_would_be_lost: "①`data/`（`.jsonl`×164 与 `.json`×85 的语料与中间产物）、`real/`、`out/`、`snapshots/`、`cards/` 五个目录的内容（本库未保留任何语料）；②SPEC.md 后 417 行（含 G2 黑名单逐词表、审核流程）；③`normalize.mjs`(13.5 KB) 与 `validate.mjs`(11.6 KB) 的实现已逐字保留（33.6 KB 四脚本），但 `merge/report/handover/diag/accept/check-long/audit` 等其余 mjs 未保留。"
references:
  - "zh-corpus/SPEC.md:11-15（唯一目标：让模型学会中文语言交流能力；判定标准不是通顺）"
  - "SPEC.md:17-32（价值排序表：语言>知识；流畅度>语感>多轮>口语差异>多样性）"
  - "SPEC.md:36-45（七类废稿：百科体/说明文/教程体/排比金句/AI 腔/编造事实…）"
  - "SPEC.md:4-5（本规范是硬约束；例外须 Lead 书面批准并登记编号）"
salvaged_code:
  - code/ws-zh-corpus/normalize.mjs
  - code/ws-zh-corpus/validate.mjs
  - code/ws-zh-corpus/expand.mjs
  - code/ws-zh-corpus/pack.mjs
reproduce: |
  1) 【语料本体不可再生】`data/`(jsonl 164 + json 85)、`real/`、`out/`、`snapshots/`、`cards/` 是按 `SPEC.md` 由写手/AI **逐条手写**产出的中文口语语料，不是脚本产物 ⇒ 删掉即永久消失。故按「② 原料还能不能拿回来」判 **keep**（唯一副本、删除不可恢复），不因「资料不进库」降档。
  2) 【部分重建】按 `SPEC.md` 的硬标准重写同分布语料：唯一目标=「让模型学会中文语言交流能力」；价值排序=①语言交流能力>知识 ②流畅度>语感>多轮行为>口语差异>多样性；七类废稿=百科体/说明文·产品文档口吻/教程体/排比金句/AI 腔套话(G2 逐词黑名单)/编造事实与数据（原文：「宁可写"我记不清具体数字了"也不许编」）。
  3) 【机械校验入口】脚本已逐字保留在 `code/ws-zh-corpus/`：`normalize.mjs`/`validate.mjs`/`expand.mjs`/`pack.mjs`（**其 CLI 我未读，用法以各脚本头部为准**；另 7 个 mjs（merge/report/handover/diag/accept/check-long/audit）未保留）。
  4) 【判据】`validate.mjs` 退出码 0 且无 G2 黑名单命中（逐词命中即废稿）；长句/重复由 `check-long.mjs` 报告。
  5) 【判据来源】SPEC.md §1.2 的价值排序（冲突时序号小者优先）与 §2 的「命中即废稿」清单 —— 阈值不是拍出来的，是规范里的硬条款。

relations:
  - type: reused_in
    target: proj-ws-brain3-research
    evidence: "brain3 的 Foundation 阶段明确做中文专项语料（00-项目深读总报告.md:58 记录 Course 27 复用 Course22 的中文专项 corpus：73,728 blocks = 301,989,888 token），与该语料规范同属中文语料供给；但工作区里未见 zh-corpus 被 brain3 脚本直接引用的字符串，故只作方向性关联"
---

## 是什么

`zh-corpus/`：中文口语交流语料的**生产规范 + 工具链**。SPEC.md 开头即声明「本规范是硬约束。任何与本规范冲突的提单、示例、"客户偏好"一律以本规范为准；如需例外，须由 Lead 书面批准并在文件顶部登记例外编号」（`:4-5`）。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么把「语言交流能力 > 知识」放第一**：知识可从别处补、语言能力补不上，错一个就毁掉一个领域（SPEC:21）。
**为什么价值排序要写死**：冲突时按序号裁决，避免「看起来都不错」时无法取舍；一句话记忆=先能说，再像人，再接得住，再有差别，最后才谈花样。
**为什么「编造事实」列废稿**：宁可写「我记不清具体数字了」也不许编 —— 与知识库自身的硬规则同源。

## ★ 怎么实现（方法、命令、参数、阈值）

生产规范（SPEC 462 行）+ 流水线脚本：`normalize.mjs`(13.5 KB)、`validate.mjs`(11.6 KB)、`expand.mjs`(7.1 KB)、`pack.mjs`（**CLI 未读，以脚本头部为准**）。
判据：`validate.mjs` 退出码 0 且无 G2 逐词黑名单命中；长句/重复由 `check-long.mjs` 报告。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- zh-corpus/SPEC.md:11-15（唯一目标：让模型学会中文语言交流能力；判定标准不是通顺）
- SPEC.md:17-32（价值排序表：语言>知识；流畅度>语感>多轮>口语差异>多样性）
- SPEC.md:36-45（七类废稿：百科体/说明文/教程体/排比金句/AI 腔/编造事实…）
- SPEC.md:4-5（本规范是硬约束；例外须 Lead 书面批准并登记编号）

## ★ 完成了什么（状态 + 可复算读数）

paused。336 文件 / 72 MB（`.jsonl` 164、`.json` 85、`.txt` 55、`.mjs` 24）；4 个流水线脚本逐字保留在 `code/ws-zh-corpus/`。**读数**：语料本体**手写、不可再生** ⇒ `deletion_readiness: keep`（不因「资料不进库」降档）。

## 到哪一步（事实层）

- 体量：**336 文件 / 72 MB**；`.jsonl`×164、`.json`×85、`.txt`×55、`.mjs`×24。
- 顶层：`SPEC.md`(27,747 B)、`normalize.mjs`(13,538)、`HANDOVER.md`(12,894)、`validate.mjs`(11,567)、`expand.mjs`(7,068)、`report.mjs`、`handover.mjs`、`merge.mjs`、`pack.mjs`、`diag.mjs`、`accept.mjs`、`check-long.mjs`、`audit.mjs`、`README-收工说明.md`、`REPORT.md`；目录 `data/`、`real/`、`out/`、`snapshots/`、`cards/`、`.tmp/`、`tmp/`。

## 结论与留下的资产（语义层）

**读过部分的核心口径（SPEC.md 前 45 行）**：

1. **唯一目标**（`:11-15`）：让模型学会中文语言交流能力——在真实语境里「把话说明白、把话接住、把话说得像人」。判定成功的标准**不是句子通顺**，而是「模型输出的中文，像一个真实的人在跟人说话」：会有停顿、会改口、会打断、会追问、会在不确定时说「我也不知道」。
2. **价值排序**（`:17-32`，冲突时序号小者优先）：
   - 一级：**语言交流能力 > 知识**（教「怎么说」，不是教「说什么内容」；理由是知识可从其他数据源补，语言能力补不上）。
   - 二级：**流畅度 > 语感 > 多轮行为 > 口语差异 > 多样性**。逐条理由：流畅度（读起来不卡，宁可糙不要断）> 语感（对味、像人）> 多轮行为（会追问、纠正、顺着上下文改口、记住上一轮）> 口语差异（书面/口语、人群、地域代际）> 多样性（多样必须服务上面各项；同一句式换十个话题不叫多样，叫过拟合）。
   - 一句话记忆（原文）：**「先能说，再像人，再接得住，再有差别，最后才谈花样。」**
3. **硬性禁止清单**（`:36-45`，命中即废稿、整条样本丢弃、不进修字流程）：百科体、说明文/产品文档口吻、教程体、排比金句、**AI 腔套话**（见第 6 节 G2 黑名单，逐词命中即废）、**编造事实与数据**（虚构人名机构、编造统计数字/引语/年份/型号/价格/地址/电话/实验结果——原文：**「宁可写"我记不清具体数字了"也不许编。」**）。

**留下的资产**：4 个流水线脚本（normalize/validate/expand/pack）逐字保留（`code/ws-zh-corpus/`，33.6 KB）。

## 坑与教训

- 这份规范把「AI 腔」做成了**逐词黑名单**（G2），而不是风格建议——这是可机械校验的做法，`validate.mjs` 应该就是它的执行者（本卡未读该脚本，故不展开）。
- 「编造事实」被列为废稿条件，与知识库自己的硬规则（禁止编造因果边）同源：**允许说"不知道"，不允许编**。

## 待办 / 可清理项

`deletion_readiness: partial`。若用户要删，优先：①SPEC.md 后半（417 行，含逐词黑名单与审核流程）；②`validate.mjs`/`normalize.mjs` 已保留但应补读并内联关键校验规则；③`data/` 与 `real/` 若含已完成语料，需先确认是否已交付他处。`cleanup_candidate: false`。