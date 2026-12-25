---
id: proj-ext-corpus
references:
  - code/ext-corpus/_distill_verify.json
  - code/ext-corpus/_list_more_zh.py:2
  - code/ext-corpus/_zh_final_stats.py:20-27
  - "手写语料部分无上游（人工撰写，不可再生）"
title: D:\语料——多语种预训练语料的口径链（筛选→去重→蒸馏→验收），原料不进库
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: 185.16 GB / 1,234 文件的多语种语料工作区。本卡只承载"怎么做出来的"：筛选（source 前缀黑名单 + answer-only + 长度阈值）、去重（去空白 sha256）、蒸馏（20 个上游 repo 与许可在 _distill_verify.json）、验收（分类统计 + manifest 回写 + 清理台账 291.08 GB）。手写语料不可再生 ⇒ keep。
tags: [语料, 口径链, 去重, 蒸馏, 数据治理, material-only]
source_paths:
  - D:/语料
  - D:/语料/_coig_and_zh_audit.py
  - D:/语料/_distill_verify.json
  - D:/语料/_已清理清单_20261026.txt
confidence: high
unread: false
material_only: true
extraction:
  read_level: full
  files_read: 9
  notes: "读 11 个治理脚本/回执中的 9 个（_coig_and_zh_audit / _finalize_zh_new / _list_more_zh / _qa_15_handwritten / _qa_overlap_15 / _zh_final_stats / _final_stats.json / _distill_audit.json / _distill_verify.json / _distill.log / _已清理清单），24 个文件 / 389,473 B 已逐字抢救。**未读语料本体**（按新标准不读、不搬）；2026-12-18 复核体量与四类子目录（1,234 文件 / 185.16 GB；四类 78.48 GB），未重读语料本体"
deletion_readiness: keep
what_would_be_lost: "**原料再生能力分三档**：(1) **不可再生的资产 ⇒ 判 keep 的原因**：`手写语料/` 与 `手写语料_纯净/`（119 个 JSONL，人工撰写/人工批准，不是可下载资料）、人工批准锚点 1 个、根目录 15 个 QA 通过且与纯净集无精确重复的连续语言文件；**且已有一次不可恢复的丢失** —— `_zh_final_stats.py:25` 原文记「历史 V2-V12 约 8.035GB 因模板泄漏/顺序破坏曾被撤销训练资格并删除，**当前未发现可安全恢复副本**」。(2) **可重下（20 条 repo + 许可在册）**：蒸馏件与新增候选（COIG-Writer、Qwen3-235B、GPT-4o Magpie、SmolTalk-Chinese）。其中 `openbmb/UltraData-SFT-2605` 标注 **gated=auto** ⇒ 需先接受上游门禁。(3) **可重算（脚本已在库）**：`四类预训练语料_最终整理/`、`zh_clean/`、`course35_corpus/` 按 §reproduce B 段重建。⇒ 删掉会永久失去 (1)。"
salvaged_code:
  - code/ext-corpus/_MANIFEST-sha256.tsv
  - code/ext-corpus/_coig_and_zh_audit.py
  - code/ext-corpus/_finalize_zh_new.py
  - code/ext-corpus/_list_more_zh.py
  - code/ext-corpus/_qa_15_handwritten.py
  - code/ext-corpus/_qa_overlap_15.py
  - code/ext-corpus/_zh_final_stats.py
  - code/ext-corpus/_final_stats.json
  - code/ext-corpus/_distill_audit.json
  - code/ext-corpus/_distill_verify.json
  - code/ext-corpus/_distill.log
  - code/ext-corpus/_已清理清单_20261026.txt
reproduce: |
  A. 重新拿到"蒸馏/新增候选"原料（上游全部在册，含许可与体量上限）
     1) 先枚举文件名与体量：GET https://huggingface.co/api/datasets/<repo>/tree/main?recursive=true&expand=false&limit=1000
        （脚本样板 code/ext-corpus/_list_more_zh.py）
     2) 按 code/ext-corpus/_distill_verify.json 的 repo 字段逐个下载到同名 folder（20 条，格式 folder=repo(size_gb,license,cap_gb)）：
        mixture_of_thoughts=open-r1/Mixture-of-Thoughts(5.7,-,7)｜opencode_reasoning=nvidia/OpenCodeReasoning(9.1,cc-by-4.0,11)｜
        openthoughts_114k=open-thoughts/OpenThoughts-114k(3.3,apache-2.0,4)｜openthoughts3_1.2m=open-thoughts/OpenThoughts3-1.2M(26.3,apache-2.0,29)｜
        chinese_r1_110k=Congliu/Chinese-DeepSeek-R1-Distill-data-110k(0.6,apache-2.0,3)｜chinese_r1_110k_sft=Congliu/Chinese-DeepSeek-R1-Distill-SFT-110k(0.0,-,3)｜
        magpie_qwen2_zh=Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese(0.5,-,1)｜coig_cqia=m-a-p/COIG-CQIA(0.3,-,2)｜
        tulu3_sft=allenai/tulu-3-sft-mixture(1.3,odc-by,2)｜bespoke_stratos=bespokelabs/Bespoke-Stratos-17k(0.1,apache-2.0,1)｜
        supenor_reasoning=Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b(23.1,cc-by-4.0,6)｜glm51_reasoning=Jackrong/GLM-5.1-Reasoning-1M-Cleaned(29.6,apache-2.0,45)｜
        ultradata_agent=openbmb/UltraData-SFT-Agent-2609(50.5,apache-2.0,55)｜ultradata_sft=openbmb/UltraData-SFT-2605(297.1,apache-2.0,60,gated=auto)｜
        openo1_sft=O1-OPEN/OpenO1-SFT(0.4,apache-2.0,37)｜medical_o1=FreedomIntelligence/medical-o1-reasoning-SFT(0.2,apache-2.0,1)｜
        numina_math=AI-MO/NuminaMath-CoT(1.1,apache-2.0,2)｜open_math_reasoning=nvidia/OpenMathReasoning(46.1,cc-by-4.0,8)｜
        science_reasoning=nvidia/OpenScienceReasoning-2(14.6,cc-by-4.0,16)｜sharegpt_zh=shareAI/ShareGPT-Chinese-English-90k(1.4,apache-2.0,2)
        另有三个候选 repo 由 _list_more_zh.py 枚举：Jackrong/Chinese-Qwen3-235B-Thinking-2507-Distill-100k、Mxode/Chinese-Instruct、opencsg/smoltalk-chinese
     3) 先量可用空间并逐源记账（样板 code/ext-corpus/_distill.log：开始 free 255 GB → 逐源 "files ok=N fail=0, on disk X GB" → 结束 free 205 GB）
     判据：每个 folder 的 files/size_gb 与 _distill_verify.json 对账；fail 必须为 0。
  B. 重建"最终整理"（顺序不可颠倒）
     1) 跑 code/ext-corpus/_finalize_zh_new.py —— ① 剔除 source 前缀命中 {'exam/','gavinluo/','EduChat-Math','meta-math/','stem_zh/','logi_qa/','human_value/'} 的行；
        ② 写 tmp 后 os.replace 原子替换（原地改写 Qwen3 的 中文语言_无CoT.jsonl）；③ SmolTalk 用 os.link **硬链接** 7 个主料名进 01_基础语言主料/06_SmolTalk-Chinese自然语言、3 个补充名进 02_中文推理补充/。
        判据：打印 QWEN_REFINED keep/drop/bad/MB 与 SMOL_MAIN / SMOL_SUP 的 (n,b,rows)。
     2) 跑 code/ext-corpus/_coig_and_zh_audit.py —— ① COIG-Writer **只取 answer 正文（never thought）**，`len(ans.strip())<100` 丢弃，去重键 `re.sub(r'\s+','',ans)`；
        ② 审计 Qwen3/GPT-4o 两份：bad-JSON 行数、含 ``` 代码围栏比例、CJK 比 = CJK 字数/alpha 字数。判据：bad 必须为 0。
     3) 跑 code/ext-corpus/_zh_final_stats.py —— 打印 主料/补充/99_候选 的 (files,GB) 与 FOUNDATION / ALL_CHINESE，并把 chinese_current 段写回 四类预训练语料_最终整理/分类总清单.json。
  C. 手写语料校验（唯一不可再生部分，必跑）
     1) code/ext-corpus/_qa_15_handwritten.py：占位符正则 \{\{[^}]+\}\}|<PLACEHOLDER>|\[PLACEHOLDER\]|TODO|TEMPLATE|变量占位|待填；
        去重键 = sha256(去空白后的 json.dumps(o,ensure_ascii=False,sort_keys=True))；逐文件打印 rows/bad/placeholder/dup/cjk。
     2) code/ext-corpus/_qa_overlap_15.py：把 手写语料_纯净/ 全行哈希建集，再算"纯净集之外"文件的精确重叠数。
     判据：placeholder=0、dup=0、与 手写语料_纯净/ 119 个 JSONL 对账一致（_zh_final_stats.py:25 的登记）。
  D. 全链验收判据
     ① _final_stats.json 的 11 个源（Ultra-FineWeb zh/en、GitHub CodeParrot、Wikipedia、peS2o、Arxiv、Cosmopedia、FineMath、Algebraic Stack、OpenWebMath、Gutenberg；总计 621.95 GB / 259,207,147 docs / 1,033,443,878,237 chars）与盘上对账；
     ② _已清理清单_20261026.txt 的 13 项（hf_dl 84.07 + zh_hf 35.91 + zh_parts_b 42.29 + code_parts 8.72 + en_parts 8.37 + blocks_code0 11.65 + blocks_code1 12.59 + blocks_en0 9.44 + blocks_en1 3.57 + blocks_zh_b0 18.47 + blocks_zh_b1 18.37 + blocks_zh_b2 18.62 + blocks_zh_b3 19.01 = 291.08 GB）不得重新出现；
     ③ 手写部分在册且无重复。
  ⚠️ 统计陷阱：os.link 是硬链接 ⇒ 同一 inode 出现在多个分类里，**各分类 GB 相加 > 物理占用**；报体量必须声明"逻辑体量"还是独占 inode 求和。
relations:
  - type: evidence_for
    target: know-ext-icl-generalization-battery
    evidence: "code/ext-corpus/_final_stats.json 的源与 `C:/本地AI/reports/K4_泛化实测结果.md:119-124` 的数据审计是同一批（该表记 开发资料 663 文件/33.5 GB、网文 640 文件/3.09 GB；本卡实测 xiaomeng成品/训练资料全部 下同为 663/640 文件）"
  - type: derived_from
    target: proj-ext-xiaomeng-product
    evidence: "code/ext-corpus/_final_stats.json 列的原始语料与 C:/AI/xiaomeng成品/训练资料全部/{开发资料,网文} 是同一批（本卡实测两侧文件数一致：663 / 640）"
---

## 是什么

`D:\语料` 是预训练语料工作区：**185.16 GB / 1,234 文件**（2026-12-18 复核）。按新标准 **本卡只承载"怎么做出来的"，语料本体不进库**（`material_only: true`）。

### 2026-12-18 复核（实测，判档不变）

- 全目录实测 **1,234 文件 / 198,818,867,116 B（185.16 GB）**（`Get-ChildItem -Recurse -File -Force | Measure-Object Length -Sum`）。较 2026-11-02 卡的 1,232 文件多 2 个：新增 `memory_store_v2-shm`（32,768 B，11-26 01:06）与 `memory_store_v2-wal`（0 B，11-26 00:42）；体量 185.16 GB 未变。
- **当前训练原料**：`四类预训练语料_最终整理/` 实测 **482 文件 / 78.48 GB**；其中 01_中文语料 331 文件 / 27.46 GB、02_英文语料 43 / 8.22 GB、03_代码语料 70 / 16.65 GB、04_数学语料 23 / 26.15 GB。`D:\生命循环\cycle.py` 的 `CurriculumCorpus` 也按它的 stage=1 白名单取料（词表 V=15414）。**它是仍在用于训练的原料：保留，不建议删除。**
- 2026-12-18 未重读语料本体，其余子目录未逐一重测；`deletion_readiness: keep` 判档不变。

## 口径链（四段，每段都有脚本与回执）

### ① 筛选

- **source 前缀黑名单**（`_finalize_zh_new.py:7` 逐字）：`('exam/','gavinluo/','EduChat-Math','meta-math/','stem_zh/','logi_qa/','human_value/')` —— 命中即 `drop`，按 **source 前缀**而非文件名匹配。
- **只取最终答案、不取思维链**（`_coig_and_zh_audit.py:4` 逐字：*"COIG-Writer: use final answer only, never thought."*）。
- **长度阈值**：`len(ans.strip()) < 100` 丢弃（`:13`）。
- **质量画像**（`_distill_audit.json`，逐 folder 抽 40 条）：记录 `status/files/gb/rows/schema/cjk_pct/think_marker_pct`。例：`chinese_r1_110k` cjk **86.3%**/think **35%**；`coig_cqia` cjk **87.6%**/think 0%（含 `human_verified`、`copyright` 字段）；`magpie_qwen2_zh` cjk 39.5%，schema 里带 **上游自带质量标记**（`llama_guard_2`/`reward_model`/`min_neighbor_distance`/`repeat_count`）；`supenor_reasoning` think 100%；`numina_math` think 2%。

### ② 去重

- **去重键 = 去掉空白后的 sha256**（`_qa_15_handwritten.py:20`）：`sha256(re.sub(r'\s+','',json.dumps(o,ensure_ascii=False,sort_keys=True)))`。
- **跨集重叠检查**（`_qa_overlap_15.py`）：把 `手写语料_纯净/` 全行哈希建集合，再对"纯净集之外"的文件逐行算 `exact_overlap` ⇒ **同一条内容只要规范化后一致就算重复**，与文件名无关。
- **占位符判据**（`_qa_15_handwritten.py:6`）：`\{\{[^}]+\}\}|<PLACEHOLDER>|\[PLACEHOLDER\]|TODO|TEMPLATE|变量占位|待填` —— 必须为 0。

### ③ 蒸馏

- **上游全部登记在 `_distill_verify.json`**（20 条：`repo`/`status`/`size_gb`/`n_files`/`license`/`cap_gb`）—— 这是"怎么重新拿到"的**权威锚**（完整清单见 `reproduce` A.2）。
- **拉取过程有日志**（`_distill.log`）：开始 `free 255 GB` → 逐源 `files ok=N fail=0, on disk X GB` → 结束 `free 205 GB` ⇒ **先量空间、逐源对账、fail 必须为 0**。实测一次成功 14 源，其中 `supenor_reasoning` 23.1 GB 耗时约 51 分钟。
- **候选不靠人记**（`_list_more_zh.py`）：用 HF tree API 按后缀筛（`.jsonl`/`README.md`/`.parquet`/`.json`）。

### ④ 验收

- **分类统计 + manifest 回写**（`_zh_final_stats.py`）：打印三个子类 (files,GB)、`FOUNDATION = 主料+补充`、`ALL_CHINESE`，并把 `chinese_current` 段写回 `分类总清单.json`。
- **原始盘量对账**（`_final_stats.json`）：11 个源，总计 **621.95 GB / 259,207,147 docs / 1,033,443,878,237 chars**。
- **清理台账**（`_已清理清单_20261026.txt`）：13 个已清目录与体量，合计 **291.08 GB**（本卡实测求和）—— **"已处置"的凭据**，防止把清掉的东西又当成"还没做"。

## ★ 一次不可恢复的丢失（判 keep 的直接原因）

`_zh_final_stats.py:25` 原文：

> 手写语料_纯净 119 个 JSONL 已全部纳入；另补人工批准锚点 1 个及根目录 15 个 QA 通过且与纯净集无精确重复的连续语言文件。**历史 V2-V12 约 8.035GB 因模板泄漏/顺序破坏曾被撤销训练资格并删除，当前未发现可安全恢复副本。**

⇒ 该批 8.035 GB **已永久丢失**；这是"资料不进库 ≠ 可以删"在本项目的实锤。

## 坑与教训

1. **硬链接会让体量统计虚高**：SmolTalk 用 `os.link` 链进两个分类（`_finalize_zh_new.py:24-33`）⇒ **各分类 GB 相加 > 物理占用**（且跨盘会失败，必须同卷）。
2. **"被撤销训练资格"是独立状态**：V2-V12 不是"没做好"，而是**因模板泄漏/顺序破坏被撤销资格并删除** ⇒ 语料治理要区分"保留/删除"与"撤销资格"。
3. **answer-only 从源头防污染**：思维链含未校验推理，直接进预训练会把"过程噪声"当知识。
4. **上游质量字段要留下**（Magpie 的 `llama_guard_2` 等）：那是**上游已算好的判据**，丢了要重算。

## 待办 / 可清理项

- 本卡不做任何删除；治理脚本与回执**已逐字抢救**，不必再依赖原盘。
- 未读（新标准下不必读）：语料本体内容与分布。

> **删除就绪度口径**：`D:\语料` 能否删除以本卡为准（本项目唯一 project 卡），当前 **`keep`** —— 过程已留全，但手写语料与人工批准锚点不可再生，且已有 8.035 GB 不可恢复前例。**这里禁止判 `ready`。**

## ★ 原理（它为什么这么做 / 机制是什么）

**语料治理 = 先定口径再收数据**：分析单元是"题目内容身份"式的**规范化内容**（故去重键取去空白后的 sha256）；蒸馏只取**最终答案不取思维链**（防未校验推理污染）；上游一律登记 repo+许可（可追责、可重下）；体量统计必须区分**逻辑体量 vs 独占 inode**（`os.link` 会让分类相加虚高）。

## ★ 参考了什么

- **蒸馏上游（20 条 repo + 许可）**：见 `code/ext-corpus/_distill_verify.json`（如 `open-r1/Mixture-of-Thoughts`、`nvidia/OpenCodeReasoning`(cc-by-4.0)、`openbmb/UltraData-SFT-2605`(gated=auto) 等）—— 完整清单已抄在本卡 `reproduce` A.2。
- **新增中文候选的来源**：`code/ext-corpus/_list_more_zh.py:2` 逐字列出 `Jackrong/Chinese-Qwen3-235B-Thinking-2507-Distill-100k`、`Mxode/Chinese-Instruct`、`opencsg/smoltalk-chinese`。
- **工具口径来源**：`code/ext-corpus/_zh_final_stats.py:20-27` 的 manifest 字段设计（`classification 总清单.json` 的 `chinese_current` 段）。
- **手写部分的来源**：**未记录**（人工撰写，无上游可考）。
