---
id: proj-ext-xiaomeng2
references:
  - C:/AI/小梦2/docs/reference/historical/dn-growth-specification
  - https://storage.googleapis.com/flywire-data/codex/data/fafb/783/
  - C:/AI/小梦2/docs/architecture/测量协议-v1.md
  - C:/AI/小梦2/docs/architecture/果蝇脑架构先验-20260923.md:6-10
  - "上述 dn-growth 副本已实测过期（16/18/20 三份漂移）"
title: 小梦2（XiaoMeng）——证据治理的持续数字主体运行时
type: project
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 一个"持续存在的数字主体"研究运行时：十环主链（观察→预测→授权→派发→后果→独立验证→误差→记忆/学习→检查点→重启），唯一目标是在题面零交集的留出上兑现 live 学到的能力。已达成 65.00%/71.96% 外推读数并自带两条负证；已用实测把「会学函数」收窄为「分层线性拟合器」。data/ 是 68.2 GB / 814,288 文件的唯一副本，删了不可恢复。
tags: [小梦, 数字主体, alife, 测量协议, 因果链, 负结果]
source_paths:
  - C:/AI/小梦2
  - C:/AI/小梦2/docs/00-唯一入口-项目现状与路线总表.md
  - C:/AI/小梦2/docs/architecture/测量协议-v1.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 9
  notes: "读全文：docs/00-唯一入口-项目现状与路线总表.md(287行)、AGENTS.md(116行)、README.md、docs/architecture/{测量协议-v1,T58,T65,果蝇脑架构先验,蘑菇体式写入通路}.md；另实测 data/ 体量与 codebase-memory-mcp 索引读数"
deletion_readiness: keep
what_would_be_lost: "**不能整体删除**。data/ = 68.23 GB / 814,288 个文件（本卡实测 2026-11-01：files=814288 bytes=73260743076），项目自身 AGENTS.md:88 明写「never committed，删除不可恢复，每一份结果文档的数字都指向它」（例：reports/T73AY-A-HOLD/run.log 是该臂唯一的证据）。另有 docs/ 558 个文档、reports/ 6,145 份臂配方与日志、192 个 py 文件。知识层已抢救（见 salvaged_code），但**验收读数的原始凭据不可重建**：删掉就只剩卡片里的转述数字。若必须收缩，先单独决定 data/ 的去留，不要连根删。"
salvaged_code:
  - code/ext-xiaomeng2/report_measurement_protocol.py
  - code/ext-xiaomeng2/check_heldout_problem_disjointness.py
  - code/ext-xiaomeng2/ruler_holdout_phase_only.py
  - code/ext-xiaomeng2/check_holdout_seen_from_events.py
  - code/ext-xiaomeng2/docs/测量协议-v1.md
  - code/ext-xiaomeng2/docs/00-唯一入口-项目现状与路线总表.md
  - code/ext-xiaomeng2/docs/T58-一次自伤事故与恢复记录-20260909.md
  - code/ext-xiaomeng2/docs/T65-教训清单与机械护栏-20260909.md
  - code/ext-xiaomeng2/docs/果蝇脑架构先验-20260923.md
  - code/ext-xiaomeng2/docs/蘑菇体式写入通路-设计-20260925.md
relations:
  - type: derived_from
    target: proj-ext-xiaomeng-v1
    evidence: "C:/AI/小梦2/AGENTS.md:1-38 与 C:/AI/小梦/AGENTS.md:1-38 逐行相同（同一套 Non-negotiable + Required change discipline）；C:/AI/通用智能/项目现状梳理与通用智能路线_20260907.md:21 记录两棵树并存且需确认哪棵是活跃树"
  - type: led_to
    target: exp-ext-t58-self-injury
    evidence: "C:/AI/小梦2/docs/architecture/T58-一次自伤事故与恢复记录-20260909.md:1 T58 事故发生在该仓的 src/xiaomeng/neural/growth.py"
  - type: led_to
    target: exp-ext-f3-info-gate
    evidence: "C:/AI/小梦2/docs/architecture/T65-教训清单与机械护栏-20260909.md:30-35 教训 B 的 F3 信息门事故与 T63/T64 撤回，是本项目内部事件"
---

## 是什么

`C:\AI\小梦2` 是一个**持续存在的数字主体**研究运行时（用户称"她"，参照系是**人**）：

- **十环主链**（每周期跑一遍）：观察 → 预测 → 授权 → 派发 → 观察后果 → 独立验证 → 误差 → 记忆/学习 → 检查点 → 重启（`docs/00-唯一入口-项目现状与路线总表.md:33`）。
- **唯一目标**：在「题目空间留出」上学会 —— live 阶段学到的能力，在**训练时题面交集 = 0、操作数数值范围也从未出现**的题上，**学习冻结时仍然兑现**（同文件 :35-36）。
- 语境：这是 通用智能 长线里的 P1 之后的工程实现，属于"数字神经生长体（DN-Growth）"路线的续作（见 `proj-ext-general-intelligence`）。

## 到哪一步（事实层）

- **唯一权威**：`docs/00-唯一入口-项目现状与路线总表.md`（2026-10-03 收口）；它取代了 5 份旧裁决/规划件，并声明"不另立任何规划文档"（:3-11）。文档状态清单在 `docs/01-文档状态清单.md`（492 份 ACTIVE/RECENT/ARCHIVE）。
- **体量**：docs 558 个文件；`src/xiaomeng/neural/growth.py` 约 13k 行、`runtime/production.py` 约 16k 行（`AGENTS.md:45`）。
- **data/**（**两套口径，不可互换，见下**）：
  - **项目自述**：`282 roots、64.8 GB`（`AGENTS.md:88`，2026-09-28 重数）；`811,374 文件、0 git 跟踪、所有结果的唯一副本`（`docs/00-唯一入口-项目现状与路线总表.md:23`，2026-10-03 收口时点）。
  - **本卡 2026-11-01 实测**（两条命令结果完全相同 ⇒ 差异**不是**隐藏文件造成的）：
    ```
    Get-ChildItem 'C:\AI\小梦2\data' -Recurse -File -Force | Measure-Object -Property Length -Sum
      → files=814288  bytes=73260743076  GB=68.23
    Get-ChildItem 'C:\AI\小梦2\data' -Recurse -File        | Measure-Object -Property Length -Sum
      → files=814288  bytes=73260743076  GB=68.23
    ```
  - ⇒ 文档的 811,374 与实测的 814,288 相差 2,914 个文件，**是时点增长，不是枚举口径**；引用时必须以实测数为准并带上日期。
- **第一次索引事实**（codebase-memory-mcp，见 `know-ext-codebase-memory-mcp-wiring`）：`C:\AI\小梦2\AGENTS.md:49` 写着 `# project id: C-AI-e5b08fe6a2a62`，但 `cli list_projects` 实测该 id 不存在（索引不在版本控制里，已丢失）。

## 结论与留下的资产（语义层）

**已达成的（每条都有可复算读数 + 两条塌掉的负证）**（`00-唯一入口...md:42-52`）：

| 能力 | 读数 | 负证 |
|---|---|---|
| 从失败里学一个函数 | 机制层 `no-usable-row` 24→12、不可辨识层 2616→72 | — |
| 外推到一位数新题面 | **65.00%**（78/120），z=+20.98 | D 6.93% / E 10.91% |
| 外推到两位数新数值范围 | **71.96%**（77/107），z=+22.30 | D2 9.20% / E2 9.26% |
| 图能逐坐标看到题内容 | 41/41 单例输入通道 | — |
| 版式无关坐标（`part:` 词汇表） | 跨宽度 71.96%；槽位坐标同条件 **8.70%** | — |

**三条把"看不懂"变成"看得懂"的读数（本项目最贵的产出）**（:67-76）：

- **R1 因果身份链断了**：**205/207 = 99.0%** 的验证事件 `is_the_current_problem = False` —— 验证器判的是**过去某帧的题**，内容坐标若取自当前观察就配上另一道题的答案 ⇒ **标签是噪声**。修后 20/20 正确、留出 9.09% → **65.00%**。
- **R2 观察的槽位版式随操作数宽度变**：A 族 `3+2=` 用槽 0/1/2；D 族 `38-58=` 用槽 0,1/2/3,4 ⇒ 同一个槽在两个族里含义不同，固定槽位上的线性模型跨不过宽度。
- **R3 验证器只判单步**：跨 4 根 **651/651** 的题全是单步 ⇒ "两步链"在当前环境**测不到组合性**。

**曾经以为会学函数，实测被收窄**（:207-224）：★I 加法（线性）留出 71.96% vs ★M 乘法（非线性）**9.28%**，z=+9.05，p<1e-6 ⇒ **机制在线性关系上成立、在非线性关系上完全失效**；定位到的设计决定是「层内无交互项，设计矩阵 `[1, left, right]`」 —— 最小二乘总能拟合出系数（训练侧很对），留出上必然预测差。**诚实结论：做出来的是"一个分层线性拟合器"，不是"会学函数的东西"**；修法是把坐标两两乘积加进候选基、仍由秩增长选。

**八条已证伪、不许再走的方向**（:54-65，含判死证据）：① 在 `predict` 层拟合下一帧（T73AX 三次零运行判死）；② 换投影族/特征族重跑（L11 三连封顶）；③ 抬 `MAX_GATED_READOUT_LAYERS`（结构封死 `64/9 < 51`）；④ 关系键上界 2/20=0.1000；⑤ 单独修饱和（灵敏度反降 0.25–0.86×）；⑥ 槽位坐标跨操作数宽度 **8.70%** 掉回随机；⑦ 两步链 vs 单步对照（651/651 全是单步）；⑧ **图读出承载决策**（falsifier G2 命中：图侧 7.23% vs 池侧 71.96%，z=+8.92）。

## 坑与教训

项目的九条开工纪律（:255-271）每一条都是真实事故换来的，其中最可复用的三条：

1. **跑臂前逐条核先决条款** —— 把 Q1–Q4 写在预登记上、一条没核就开跑，结果 B′ 根本没测到图读出却一度看起来像 G2 命中。
2. **写新代码前先读周围代码** —— 一轮里写 4 个 bug（无条件的门、符号方向反、属性名 `_subgraph`（真名 `_dn_subgraph`）、拟合特征取错来源），前三个被测试抓住，**第四个只有跑臂后的机制读数才抓到** ⇒ 单测覆盖还不够。
3. **默认关逐位不变；不声明 ⇒ 一个字节都不改**（第 5 条被破过一次：身体没声明 `coordinates` 时也塞 `None`，形状变了、把既有测试打红）。
4. **写语料/文件一律 `write_bytes`，不用 `write_text`** —— Windows 上 `\n` 被翻译成 `\r\n`，清单哈希与盘上文件**每行差 1 字节**（本轮实测差 480002），运行时报 `SegmentManifestError`（:268-270）。
5. **`data/` 不删不改移**（不可恢复，所有结论的唯一凭据）；**只 commit 不 push**（:266-267）。

红队自检（:275-287）同样要带走：★M 臂只有 1 条、97 条留出、训练侧只 12 道题 ⇒ 方向稳、效应量别当准数；"非线性失效"还有第二种解释未排除（坐标分布太窄）；本件所有自己写的数字**都应默认打折看，直到被独立复算**。

## 待办 / 可清理项

- `debug-run/q_prefix_growth_module.py`、`debug-run/w_sensitivity.py`、`.t72-backup-growth.py.bak` **不是备份**，是历史判据锚点（`AGENTS.md:109`）—— 不要清。
- `reports/*/src-prefix-*/`（18 棵树）**不是陈旧源码副本**，是证伪测试应当**失败**在前缀上的证据（`AGENTS.md:111-116`）—— 不要当重复清理。
- 根目录存在大量 `.pytest-basetemp-*`、`.pytest-tmp-*` 等临时目录，可作 `cleanup_candidate` 候选（**仅建议**，未核对是否被测试引用；见 `C:\AI\小梦` 同类目录曾被保留的先例）。
- **给小梦2 跑 codebase-memory-mcp 的索引：正确性已证、性能未证（两件事分开写）**：
  - ✅ **依据（工具按 `.gitignore` 排除，已受控实测并复现）**：在样本仓 `D:\知识库\_audit\_tmp\cbm-sample`（`.gitignore` = `data/*` + `!data/.gitkeep`，`src/` 与 `data/` 各埋一个独有函数名）上：
    ```
    cli index_repository --repo_path <sample>
      → {"not_indexed_files":{"files":[{"path":"data/hidden_marker.py","reason":"gitignore"}]},"status":"indexed"}   (nodes 18/edges 17)
    cli search_code --project <sample> --pattern VISIBLE_MARKER_FN   → results: 1   (total_grep_matches: 1)
    cli search_code --project <sample> --pattern DATADIR_SECRET_FN  → results: 0   (total_grep_matches: 0)
    ```
    而 `C:\AI\小梦2\.gitignore:4` = `data/*`、`:5` = `!data/.gitkeep`（本卡实读；**注：不是第 6 行**，第 6 行是 `models/*`）⇒ `data/**` 会被按 git 语义排除，索引**不会**扫那 81 万个文件的内容。
  - ⚠️ **残留风险**：`.gitignore` 排除的是**文件内容**；`data/` 目录本身的**枚举开销未测**（814,288 个文件不在样本量级），属**性能风险，不是正确性风险**。
  - **结论**：可以索引；首次执行前对 `data/` 的枚举耗时留出预期。别把这条读成"已验证安全"。

## ★ 原理（它为什么这么做 / 机制是什么）

**把"结论"钉在可复算的读数上**：唯一目标是"在题面零交集的留出上兑现 live 学到的能力"，而测量必须走冻结的 `measurement-protocol-v1`（三种分母并列、零假设同侧同批复算、阳性对照、判失归侧）；任何门/口径改动接生产前必须先用只读探针量出 on/off 差值。

## ★ 参考了什么

- **它的学习原型**：`C:/AI/小梦2/docs/reference/historical/dn-growth-specification/`（**已实测为 2026-09-03 的陈旧快照**：18/21 逐字节相同，16/18/20 已漂移）—— **"参考了、且已知它过期"** 本身就是本条要记的事实；权威原文在 `C:/AI/xiaomeng成品/数字神经生长体：DN-Growth/`（见 `proj-ext-xiaomeng-product`）。
- **外部连接组**：`C:/AI/飞脑研究/fafb-783/`（公开桶 `https://storage.googleapis.com/flywire-data/codex/data/fafb/783/` + Nature 2024 doi:10.1038/s41586-024-07558-y，逐字记在 `docs/architecture/果蝇脑架构先验-20260923.md:6-10`）。
- **自持权威**：`docs/00-唯一入口-项目现状与路线总表.md`、`docs/architecture/测量协议-v1.md`（唯一实现 `scripts/report_measurement_protocol.py`）、`docs/architecture/project-operating-laws.md`(261 行/11 条法)。
- **本机记忆库（外部已核实结论）**：`C:/Users/<user>/.dsh/memory/topics/local-error-*.md` 等（不含本项目自身结论）。