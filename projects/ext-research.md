---
id: proj-ext-research
title: "D:\\研究 — 连续思维数字生命主文档库（LifeModel 研究 00–67 号）"
type: project
status: archived
created: 2026-12-18
updated: 2026-12-18
summary: "连续思维数字生命研究主文档库（实测 2,878 文件 / 63,049,919,606 B = 58.72 GB，life 占 54.59 GB 为旧 LifeModel 实现与权重产物）。66 篇根 md 与 13 个核心源码文件已逐字抢救；主线 12-11/12 转向高维整体算法，现行结论以 00 号入口与 67 号纯推导为准，学会且不忘、省算力等能力门多数未兑现。"
tags: [连续生命, LifeModel, 高维算法, 写律, 否定链, 自研模型, 索引]
source_paths:
  - D:/研究
  - D:/研究/00-总索引-现行唯一入口-v0.1.md
  - D:/研究/67-统一连续算法纯推导-v0.1.md
  - D:/研究/life
  - D:/研究/tmp
  - D:/研究/evidence
  - D:/研究/archive
  - D:/研究/handoff
  - D:/研究/tools
confidence: medium
unread: false
extraction:
  read_level: partial
  files_read: 18
  notes: "读全文或关键节的有 00、67、41、43、51、54、33、35、49、63、64、65、66、README、life/README、life/checkpoints/README、handoff/README、tmp/README；其余 52 篇根 md 与 13 个源码文件仅逐字复制；evidence/tmp/archive 原始回执与全部 tests 未读。"
deletion_readiness: partial
what_would_be_lost: "若现在删 D:\\研究，会失去未进库的部分：(1) life/ 401 文件 / 58,611,347,010 B（54.59 GB）的旧 LifeModel 实现运行产物与权重：checkpoints/compiled_35b_self 下 weights.pt 16,383.5 MB、initial.pt 16,383.5 MB、weights_int8.pt 11,377.8 MB、initial_int8.pt 11,377.8 MB（合计约 55 GB），以及 s1_d256…s5_d256、s3b_d256、s4b_d256 七个 checkpoint（各约 49 MB 权重）；未复制，且未验证能从外部源重建。(2) evidence/ 418 文件 / 2,532,602,362 B、tmp/ 616 文件 / 1,354,824,643 B、archive/ 1,239 文件 / 547,838,590 B 的原始回执、脚本与备份，以及 handoff/ 22 文件（含三份时间线 txt）、tools/ 116 文件 / 1,350,152 B 中除读过的 README 外的全部内容。(3) 52 篇未通读根 md 的语义尚未落入正文（原文已进库）。"
reproduce: |
  重新得到可用的研究基线（不需要原始权重时可只走 1–2 步）：
  1) 读 code/proj-ext-research/docs/00-总索引-现行唯一入口-v0.1.md §一–§四（目的、方向、现状、判据），再读 67 号 §0–§7（统一算法与固定键/受约束写入推导）、49 号（否定链与 V1–V38 现行结论）、66 号（零件总账）。
  2) 复算核心数学：用 67 号 §2 的 V=VK⁺K 兼容判据与 §6 的 ΔW = r k⊥ᵀ/‖k⊥‖²（本卡「关键代码」内联实现）；参数取任意随机 K、V 可复核残差 ||V(I−K⁺K)||_F。
  3) 跑旧 LifeModel 单测需 Python+PyTorch 与 Rust：源码在 code/proj-ext-research/life/life/ 仅存 13 个核心文件，完整运行树未入库；原文 README 记录 `python -m pytest`（快测）、`python -m pytest -m slow`、`cd store && cargo test --release`。
  4) 若必须复算 64/65/54 的读数：按对应编号报告重跑其脚本与语料（64 需编译身体逐位置状态 s2_states.npz、65 需 D:/语料/zh_clean/clean_c.jsonl 头部 2000/200 篇、54 需 35B 专家关联采集）；这些数据与脚本未进库，无法只凭本卡复算。
references:
  - "https://arxiv.org/abs/2306.13812"
  - "https://arxiv.org/abs/2201.02177"
  - "https://arxiv.org/abs/2301.05217"
  - "https://arxiv.org/abs/2606.24752"
  - "https://doi.org/10.1038/s41586-023-06668-3"
  - "https://arxiv.org/abs/1905.12588"
  - "D:/研究/33-研究报告-对比实验前沿与差距定位-20261203.md 附录A"
  - "D:/研究/35-研究报告-组合如何从数据涌现-20261203.md 附录"
  - "D:/研究/63-持续变强理论-生物CLS与完整解法-v0.1.md:51-66"
  - "D:/研究/66-全部研究的分类筛选与组合-v0.1.md §七（证书来自 D:/试验/verify/theory_certificates.json）"
salvaged_code:
  - "code/proj-ext-research/docs/00-总索引-现行唯一入口-v0.1.md"
  - "code/proj-ext-research/docs/04-固定核心与记忆区-设计-v0.7.md"
  - "code/proj-ext-research/docs/04-固定核心与记忆区-设计-v0.8.md"
  - "code/proj-ext-research/docs/05-实现原则与最小骨架-v0.1.md"
  - "code/proj-ext-research/docs/06-一个模型-代码级设计-v0.1.md"
  - "code/proj-ext-research/docs/08-代码级设计-统一注意力替换LibCross.md"
  - "code/proj-ext-research/docs/09-代码级设计-快慢两种学习与睡眠巩固-v0.1.md"
  - "code/proj-ext-research/docs/10-代码级设计-稀疏记忆与逆熵门-v0.1.md"
  - "code/proj-ext-research/docs/11-接口约定-草稿纸（思维链）-v0.1.md"
  - "code/proj-ext-research/docs/12-代码级设计-上层终身学习与核心生长-v0.1.md"
  - "code/proj-ext-research/docs/13-代码级设计-训练系统（数据+课程+GPU）-v0.1.md"
  - "code/proj-ext-research/docs/14-交接文档-20261201.md"
  - "code/proj-ext-research/docs/15-研究报告-六问证据与方案-20261201.md"
  - "code/proj-ext-research/docs/16-代码级设计-睡眠统一规则与做梦-v0.1.md"
  - "code/proj-ext-research/docs/17-代码级设计-事件式临时记忆-v0.1.md"
  - "code/proj-ext-research/docs/18-代码级设计-体格定案-v0.1.md"
  - "code/proj-ext-research/docs/19-代码级设计-后台异步检索-草案-v0.1.md"
  - "code/proj-ext-research/docs/21-代码级设计-成长曲线实验-v0.1.md"
  - "code/proj-ext-research/docs/22-代码级设计-经历教会数学-v0.1.md"
  - "code/proj-ext-research/docs/23-想法备忘-三路稀疏梯度-v0.1.md"
  - "code/proj-ext-research/docs/24-一体成型施工图-流式稀疏学习-v0.1.md"
  - "code/proj-ext-research/docs/25-研究报告-学习效率与少样本规则归纳-20261202.md"
  - "code/proj-ext-research/docs/26-代码级设计-元学习组合泛化-v0.1.md"
  - "code/proj-ext-research/docs/27-代码级设计-结构对齐检索-v0.1.md"
  - "code/proj-ext-research/docs/28-学习本质整体分析-20261203.md"
  - "code/proj-ext-research/docs/29-研究报告-架构浓缩与学习路线-20261203.md"
  - "code/proj-ext-research/docs/30-研究报告-统一学习算法数学理论-20261203.md"
  - "code/proj-ext-research/docs/31-整体重构蓝图-我们的算法×简架构-20261203.md"
  - "code/proj-ext-research/docs/32-研究报告-成熟大模型组合机制与融合-20261203.md"
  - "code/proj-ext-research/docs/33-研究报告-对比实验前沿与差距定位-20261203.md"
  - "code/proj-ext-research/docs/34-P1预注册判据-20261203.md"
  - "code/proj-ext-research/docs/35-研究报告-组合如何从数据涌现-20261203.md"
  - "code/proj-ext-research/docs/36-研究报告-模型手术与能力结构移植-20261203.md"
  - "code/proj-ext-research/docs/37-算法优化发现与统一律v2-20261203.md"
  - "code/proj-ext-research/docs/38-研究报告-前沿数据效率基准-20261203.md"
  - "code/proj-ext-research/docs/39-设计-先验积木仓库与质检门-v0.1.md"
  - "code/proj-ext-research/docs/40-推理审查-单种子结论可靠性与冻结必要性-20261204.md"
  - "code/proj-ext-research/docs/41-连续思维持续学习的模型该是什么样-推理-v0.1.md"
  - "code/proj-ext-research/docs/42-经历改变后果的完整理论-推理-v0.1.md"
  - "code/proj-ext-research/docs/43-必须同时成立的全部条件-完整理清-v0.1.md"
  - "code/proj-ext-research/docs/44-学会且不忘首次通过-完整实验记录-v0.1.md"
  - "code/proj-ext-research/docs/45-三层接通的全部关联与条件-完整清单-v0.1.md"
  - "code/proj-ext-research/docs/46-历史错误checklist与本轮条件映射-v0.1.md"
  - "code/proj-ext-research/docs/47-完整推理-原生编译到最终结果-v0.1.md"
  - "code/proj-ext-research/docs/48-编译身体经历改变后果-全局关联与条件-v0.1.md"
  - "code/proj-ext-research/docs/49-项目整理-否定链与现行结论-v0.1.md"
  - "code/proj-ext-research/docs/50-自研模型缺点修复与编写-v0.1.md"
  - "code/proj-ext-research/docs/51-学会且不忘完整推理-全部条件与实现路径-v0.1.md"
  - "code/proj-ext-research/docs/52-保旧内生于架构-完整理论-v0.1.md"
  - "code/proj-ext-research/docs/53-目的导向整理-手段账与缺口-v0.1.md"
  - "code/proj-ext-research/docs/54-施工52与PKM化-验收-v0.1.md"
  - "code/proj-ext-research/docs/55-模型不是软件-统一原则与省算力正路-v0.1.md"
  - "code/proj-ext-research/docs/56-内生激活稀疏省算力-验收-v0.1.md"
  - "code/proj-ext-research/docs/57-全网同类研究整合-取长补短-v0.1.md"
  - "code/proj-ext-research/docs/58-RASP权重级省算力-验收-v0.1.md"
  - "code/proj-ext-research/docs/59-专家编译入稀疏结构-验收-v0.1.md"
  - "code/proj-ext-research/docs/60-活着验收-反馈与持续变强-v0.1.md"
  - "code/proj-ext-research/docs/61-小梦SFT语料处理-v0.1.md"
  - "code/proj-ext-research/docs/62-清理记录-v0.1.md"
  - "code/proj-ext-research/docs/63-持续变强理论-生物CLS与完整解法-v0.1.md"
  - "code/proj-ext-research/docs/64-高维联想核-验证-v0.1.md"
  - "code/proj-ext-research/docs/65-写律从零训练小身体-v0.1.md"
  - "code/proj-ext-research/docs/66-全部研究的分类筛选与组合-v0.1.md"
  - "code/proj-ext-research/docs/67-统一连续算法纯推导-v0.1.md"
  - "code/proj-ext-research/docs/INDEX-连续生命-20261203.md"
  - "code/proj-ext-research/docs/README.md"
  - "code/proj-ext-research/life/README.md"
  - "code/proj-ext-research/life/checkpoints/README.md"
  - "code/proj-ext-research/handoff/README.md"
  - "code/proj-ext-research/tmp/README.md"
  - "code/proj-ext-research/life/life/model/config.py"
  - "code/proj-ext-research/life/life/model/model.py"
  - "code/proj-ext-research/life/life/model/memory.py"
  - "code/proj-ext-research/life/life/model/gdn.py"
  - "code/proj-ext-research/life/life/run/life.py"
  - "code/proj-ext-research/life/life/run/sleep.py"
  - "code/proj-ext-research/life/life/train/train.py"
  - "code/proj-ext-research/life/life/train/writelaw/solvers.py"
  - "code/proj-ext-research/life/life/train/writelaw/driver.py"
  - "code/proj-ext-research/life/life/core/model.py"
  - "code/proj-ext-research/life/life/core/life.py"
  - "code/proj-ext-research/life/life/compile/compile_35b.py"
  - "code/proj-ext-research/life/life/gpu/kernels_resident.cl"
cleanup_candidate: true
cleanup_reason: "58.72 GB，其中 life 54.59 GB 为旧 LifeModel 实现与权重产物；66 篇根 md 与 13 个核心源码已逐字抢救。deletion_readiness=partial：大权重与 evidence/tmp/archive 原始回执未入库，先决定权重去留并补搬后再删，不建议现在直接整目录删。"
relations:
  - type: reused_in
    target: proj-ext-test
    evidence: "D:/试验/FINAL_ARCHITECTURE.md §1.2「保留的强证据：本地 D:\\研究 的精确外存、非 i.i.d. 边界、MDL 付费与证据纪律可复用」"
  - type: reused_in
    target: proj-ext-research2
    evidence: "D:/研究2/README.md:7-9「唯一核心 = D:\\研究 v3.00 §10.6 结构化预测记忆（impl2/）」"
---

## 是什么

`D:\研究` 是「活着的连续思维数字生命」研究主文档与旧自研模型 `LifeModel` 的工作目录。`00-总索引-现行唯一入口-v0.1.md` 是**唯一权威入口**（`docs/00-总索引-现行唯一入口-v0.1.md:1-5`），`README.md:1-12` 只是指路牌。根目录 66 个 md 编号覆盖 00–67（缺号未发），`INDEX-连续生命-20261203.md` 是 12-03 的历史地图。

目录分工（`README.md:5-13`、`tmp/README.md`）：
- `life/`：旧自研模型实现（PyTorch 模型 + Rust `store` + 在线生命循环 + 训练器/写律训练器 + checkpoints），54.59 GB，约占整个目录 93%。
- `evidence/`（2.36 GB）：12-03 前后的实验证据与回执。
- `tmp/`（1.26 GB）：各轮工作目录脚本、回执与中间产物；`tmp/README.md` 标注 `hdac_work/`、`wltrain_work/` 在用，`arch52_work/`、`cleanup_*` 保留，`expert_assoc` 5.36 GB 已删并可重建。
- `archive/`（0.51 GB）：旧设计、旧索引、旧日志、旧代码备份（含 `life-20261129` 等）。
- `handoff/`（22 文件，461,773 B）：12-01 交接包，三份对话时间线 txt + 量具脚本；`handoff/README.md` 说明其为原始材料、非现行规范。
- `tools/`（116 文件，1,350,152 B）：验证器与审计脚本（WriteLaw、WVPT、conformal 等）。

## ★ 原理（它为什么这么做 / 机制是什么）

### 1. 目标与现行方向（00 号）

目的四条（`00-…:7-9`）：**活着的连续思维数字生命** —— ①学会且不忘（持续变强，不是保持）②经历改变后果 ③同等能力更小算力 ④跳过训练（手段，不是禁令；训练够快就自己训练）。

2026-12-11/12 转向（`00-…:11-25`）：目标完全转向**高维整体智能算法研究**——找到怎样让目标能力通过训练长出来，并能持续思考、从经历中改变和泛化。现有训练、35B 权重与高维成果只作为证据与可借用方法；「身体＝自研连续思维架构（LifeModel）」；35B 移植是「跳过训练」的手段，不是身体本身。「身体＝能量账／摄入／死亡」的旧框架已撤回（`00-…:24`；`66-…:218-225` 说明能量只是手段、不是生命的根）。查表线（键分离度、9 选 1 命中）已降级，不再作为主线（`00-…:25`）。

瓶颈判断（`00-…:56`）：**组合不是零件**——单个零件了解很多，但所有东西不能同时组合。零件总账见 66 号（四栏：是什么／状态／成立条件／与谁互斥）。

### 2. 统一连续算法与轨迹信用（67 号纯推导）

67 号 v0.2 的总体算法（`67-…:8-49`）：以已有强智慧权重作初始能力，每拍先按因果顺序由当前完整权重产生行为与预测，真实结果到达后用**整条实际计算轨迹上的误差**改变同一组完整权重：

- 内层：`(a_t, ô_{t+1}) = F_{Θ_t}(o_t)`，`e_t = o_{t+1} − ô_{t+1}`，`Θ_{t+1} = Θ_t − η_t ∇^{trajectory}_{Θ_t} ℓ_t`。
- 外层：用完整经历 H 训练整体学习者，再用独立后续情境 Q 评价：`(Θ₀*, Ψ*) = argmin E_{H,Q}[ L_Q(Θ_T(Θ₀,Ψ,H)) ]`；梯度穿过 H 中每次内层更新。MAML/OML、学习轨迹蒸馏、delta 写律与重放都是可用内层/外层手段。部署时不重置，真实结果持续改变同一主体。

关键数学边界：
- **固定线性映射的联合兼容**（67 §2，`67-…:69-120`）：`min_W ||WK−V||²_F = ||V(I−K⁺K)||²_F`，精确 iff `V = VK⁺K`，等价于 `∀c，Kc=0 ⇒ Vc=0`。`n>d` 只保证存在线性依赖，不保证目标违反它；同键异确定值才不相容，联合平方解给均值。Welch 界只给跨键平均几何下界 `(n−d)/d`，不是每个键的实测耦合，也不证明「必须用门」。
- **组合需要交互项**（67 §3，`67-…:122-140`）：若 `f(x,y)=a(x)+b(y)+c`，混合差分恒 0；XOR 混合差分为 −2，纯可加不可能精确表达。无序加和对交换不变，顺序敏感行为需要非交换作用。数学只说须有交互/次序信息，未规定槽位、TPR 或门。
- **历史压缩的行为等价边界**（67 §4，`67-…:142-155`）：压缩 `z=E(H)` 若合并了在任一允许未来输入下行为不等价的历史，任何只读该状态的后续算法都无法正确区分；可忘的充要边界是被合并历史在所有允许未来下行为等价。有限状态对开放环境未必充分。
- **延迟后果信用**（67 §5，`67-…:157-194`）：可微轨迹 `∂L/∂a_t = B_tᵀ J_{t+1}ᵀ…J_{t+τ−1}ᵀ ∇ℓ`；离散随机策略用 score-function 恒等式。单步 delta 只是局部平方误差对联想矩阵的梯度，不含跨时间链。数值反例：`y=w a x`，局部规则方向可与全局梯度相反；`z_{j+1}=λz_j+b a_j` 的灵敏度 `bλ^{τ−1}`（λ=0.5、τ=9 → b/256）。
- **保旧线性写入**（67 §6，`67-…:196-275`）：令 `P_o=K_oK_o⁺`，`K_{new|old}=(I−P_o)K_n`，`R=V_n−W₀K_n`，则受约束 `min||ΔW K_n−R||² s.t. ΔW K_o=0` 的解为 `ΔW*=R K_{new|old}⁺`；精确保旧学新 iff `R=R K_{new|old}⁺K_{new|old}`。单条新键且 `k⊥=(I−P_o)k ≠ 0`、`r=v−W₀k` 时，闭式 `ΔW = r k⊥ᵀ / ||k⊥||²`；若 `k⊥=0`，只有 `r=0` 才可行。旧键占去 r_o 维后新独立键最多 d−r_o 条；再多的线性相关目标必须遵守同一关系。
- **整体行为变化的局部可行性**（67 §7，`67-…:277-318`）：堆叠 `A=[J_n;J_o]`、`b=[e;0]`，线性化 `AΔθ=b` 精确可行 iff `b∈Range(A)`；正交投影残差为 `b−AA⁺b`，固定线性化下重解同一目标不再改善。仅约束到指定局部线性化，不外推整张非线性网络。
- 受伤算例（67 §10，`67-…:371-423`）：平方误差单键切面 `W←W+η e kᵀ/||k||²`，取 λ=0.5、初预测 0、实际受伤 1 → 预测 0.5 → 同情境再受伤 0.75 → 之后同触碰未受伤 0.375。明确边界：预测受伤不等于选择避开；判断由训练权重、经历与当前情境共同形成，不由预测误差单独生成。理论稿不构成能力已实现。

### 3. 否定链与现行有效结论（49 号）

`49-…:40-210` 按 A–F 六个时段列 **128 条主链**（提出→否定/修正/取代）。`49-…:269-332` 只列未被否定的 **38 条现行结论 V1–V38**（治理/判据 10、权重摊 14、模型摊 10、交叉摊 4）。代表性否定/限定：
- 35B 专家/头「重度叠加存储」被几何近正交否定；`output.weight ≠ token_embd`（35B untied）成立，读/写透镜必须分用。
- 「full_replication 只重构 down 矩阵」不等于整套专家函数；「仅剩工程放大」成批撤回（预写链/外部读出/数据损坏/只重构 down）。
- 三轴证伪「小 life 逐层无损镜像」：宽度（源块输出 2048 满秩、下游读矩阵满秩）、头维（dk=128 键空间不可拆、值轴可拆）、深度（一块一层秩一增量）；40 层跳层消融无一冗余，省算力不能砍层。
- 五门课走偏，主路径改回 `run/life.py` 连续生命循环；递归调度 harness 被否（life 是连续思维不是递归循环）；知识库/蒸馏建库 detour 被禁（「要移植不是训练」）。
- V37 反馈闭环负结果：编译身体（仅 delta 快权重可写）上坏果未减说法（`我去商店 12.0↑`，holds=False），根因是缺「按后果误差更新慢层」学习路；修正方案在 48 号，int8 正式验收未出。
- 还有「不把记忆判定当智能」「评估器是最大风险面」等纪律（`49-…:283-285` 判据体系 V9；V10 性能纪律）。

### 4. 前沿定位与组合涌现（33、35 号）

- 33 号（`33-…:19-46`）：负责人「很多难题已被更巧方法绕过、只差整套做成」判断**部分成立、部分被证伪**。系统级难题（灾难性遗忘、自训闭环崩塌、无界上下文算力、稀疏容量不增算力）部分绕过/追平；但**组合泛化/变量绑定（F7）、慢网可塑性损失、常数态精确检索是真缺口/公开难题**，且不少「绕过」与前沿同一洞察（Meta Memory Layers、Gerstgrasser 累积重放、Grazzi 等），不能自吹独门。delta 基质 as-is 做不了 parity（需负特征值 β>1）。
- 35 号（`35-…:11-25`）：宏观结构从局部误差 + 数据中涌现是**有定理/实验支撑的真命题，但只在分布内/固定结构内**；数据规模必要非充分。MLC 用约 140 万参数标准 Transformer + 10 万 episode 元训练得到分布内系统性，原文明说能力来自数据不是架构；grokking 显示数据越少所需优化步数越多；Willkomm 2026 证明 10 万 episode 后组合仍可失败；**分布外真组合涌现当前无稳健实证，全领域开放**；手装固定符号模块（BPL/TPR/NMN）买不到宏观组合。
- 42/43 号条件论：`43-…:73-87` 指出 C 组（C1 归因 ∧ C2 参与痕迹 ∧ C3 保旧）必须同时，D 组（D1 空位 ∧ D2 去用 ∧ D3 分离）必须同时；但 `43-…:121-130` 随即实测 C3「零空间写入」不可行：1009 个共享格日常读出雅可比行聚合秩=256 满秩，故 C3 枢纽论作废，保旧只能靠路由到非日常格 + 复习。这些是阶段性推导，部分已被后续 51/60/64 限定。

### 5. 持续变强理论与高维联想核（63、64、65、54 号）

- 63 号（`63-…:14-47`）：已量「被复习的旧 d_old=+0.5~+1.1（越用越强），没复习的旧 −0.32~−0.45（漂）」，机制在工作，但复习覆盖率仅约 17%（83% 旧没被强化）。理论方子：①止损（冻读出几何小参数但**时间尺度标量不冻**，lr 2e-4、σ 压 delta、交织比回 44 号 10 日常）②全覆盖复习 ③慢巩固（睡眠 lr < 在线 lr）④新事实净学习 ≥+2；`d_old` 只观测不当硬门。**这是理论稿**：P9 开跑后按负责人令停止、未完成教学轮；笔记本方向试到底不通（63 §七）；R9 量具污染后已根修（63 §六）。三点硬约束：曲线是两点定两参数、零自由度，中间值是外推不是预测；净学习假设未验。
- 64 号（`64-…:9-39, 126-305`）：连续算子版用固定随机特征 `φ(h,E)=ReLU(W_r·(h⊛E))`、绑定用循环卷积、联合伪逆写律。读数：连续随机特征上**单遍顺序写律残差 0.57–0.96（失败）**，联合伪逆 1e-6；绑定+算子把换说法末 token→答案 9 选 1 从 1–6/9 提到 R35 9/9、m35 8–9/9；异前缀 B 族 150/180（m35 卷积有自环，低维固定投影码仅 49/180）；但「不是这件事」仍混：0/140 旧句达到 B 族本链均值，可 39/180 真说法低于旧句中位 0.56，89/140 旧句堆到同一答案（中国→北京）；加「日常类→零」后留出旧句读出范数降到事实的 5–15%、B 族 126/180（与另套训练对不可直比）；流动只在答案自环使答案为不动点时成立，不是自主想出；约 10–20% 句子两次提取状态差 1e-2 量级，逐位可复现不成立；解析算力：读一次 2.95%、写一条 4.43%，显卡实测未做。
- 65 号（`65-…:8-34, 36-107`）：同一小身体 d128/GGAG/3.98M、同一 8192 token chunk、CPU 8 线程上，**纯写律从零训练不成立**：不训练 9.355/9.355；写律各臂留出 12.042–12.976（均不如不训练）；梯度 1/16/64/192 步留出 9.353/9.076/6.917/6.526（192 步 55.8 秒）。根因定位：①读出解有效（同批 9.36→6.29），但 tied 读出写回改变输入嵌入，状态 cos 0.035、损失升到 14.14（笔已分离的 `life/core` 上未验）②层间目标恒等拉回不成立（上层改变量 cos 0.31–0.73、放大 1.4–3.2 倍）。自检四条未通过。梯度 2M token 也还复读、没到「能说话」。C9/C10 要求：算力算子只许矩阵乘/逐元素/gather-scatter，连续思维须张量递推，不能逐 token Python 循环或每步回 CPU；压力→生长尚未接上。
- 54 号（`54-…:16-27, 64-78, 92-128`）：块 1（52 架构：成熟度调制 + 新经历流新格 + 逆熵门降为只记账）已施工，143 项回归过，s2 上 44 号配方复验调制开/关均 9/9 事实、10/10 日常、0/10 漂移；T1 组级 ρ=0.927 过、**逐格 ρ=0.426 未达**，GDN 调制 ρ=−0.14 默认关。块 2 专家 PKM 化：仅最后 1 层 L39 保能力（top1 0.4961=基线，k=8），全 40 层塌到 0.093；且该层朴素全键 PKM 反而慢（202 ms vs 基线 183 ms），半键分解退化为 95 格承载 3575 键铺平（cos 0.017）。**「同等能力更小算力」经此路线本轮未兑现。**

## ★ 怎么实现（方法、命令、参数、阈值）

### 1. 旧 LifeModel（`life/README.md:6-12, 14-50`）

- 包结构：`life/model/`（门控 delta 层 GDN 快权重、滑窗注意力 + 读记忆、稀疏键值记忆 PKM、整个模型、库接口）；`life/run/`（逐拍生命循环、在线学习、睡眠重放、身份）；`life/train/`（训练器、玩具世界、词面老师）；`life/tools/`（`ruler.py` 量具、`raise.py` 养育、math_experience、growth_curve）；`store/`（Rust：append-only 日志 + 精确 int8 近邻 + 崩溃恢复）；`tests/`（pytest 快测/慢测 + `cargo test --release`）。
- 一次 forward（`life/README.md:14-23`）：第 0、1 层（G，因果，一生不变）→ 第 2 层激活 h2；切句后整句平均（扣至此平均公共分量）投影成卡/钥匙，h2 按行 int8·2^e 量化入库；句末入库，每 `fan` 段收一事（句→段→事，卡=子卡之和、内容=子内容平均并排）；按需检索只在工作窗外、两轮找（第 2 轮拿第 1 轮没解释掉的部分）；第 2–7 层 A=滑窗注意力+读记忆，G 层为不同时间尺度快权重，`pkm_layers` 的 FFN 是共享值表稀疏键值记忆；窗口末接力最后查询借回、按句内损失写重要度。
- 学习（`life/README.md:25-32`）：`Life.tick()` 以外部内容 token 为真值走 masked CE；上层共享参数 AdamW，PKM 值表 `SparseAdam` 只更新实际读到的行；自生成 `<说>/<想>/<动>` 只作上下文不更新 θ/M；没有外界真值时只前向不反传、不推进 online_steps；`online=False` 冻结 θ/M，与旧 feed() 逐位一致；睡眠与白天共用 `_learn_batch/learn_step` 和持久优化器，没有接受/回滚门。
- 睡眠（`life/README.md:34-41`）：清工作窗、不清快权重（按各层遗忘速度衰减睡眠时长）；重读旧事、写一句带指针的「想」；按年龄分层抽经历；只把外感/体感/后果 token 当学习目标；做梦只从真实共现且相似经历生成原型标「想」、不当真值。
- 生长（`life/README.md:43-50`）：`grow_memory(n_new)` 把格子 n²→n_new²，旧 (i1,i2) 值按乘积键地址原样搬走、旧半键行不变，只向外加新格；`grow_ffn(new_ffn)` 只长上层稠密 FFN，新神经元输入权重取旧均值、输出为 0（函数严格不变，但 00 号 §六·七实测这样新单元不分化，应改随机行+零输出列）；`grow_memory` 自动触发默认关（`pkm_grow_tau=None`、`pkm_grow_step=0`），什么时候长由人调用。

### 2. 已量参数与阈值（按报告）

- 54 号块 1（`54-…:42-49`）：成熟度 `σ(usage)=1/(1+(usage/u0)^p)`；`u0=8607`（s2 usage 中位数）、`p=1`；句级 match q25 `τ=6.585`（100 新 vs 100 旧分离点，准确率 0.92，AUC 0.955；token 级仅 0.607 须句级聚合）。调制乘在 `step()` 后按行回缩 `V_i←V_old+σ_i(V_new−V_old)`，与任意优化器等价于 lr_i=lr·σ_i，不能乘在 loss/梯度（会被 AdamW 归一化抵消）。
- 65 号（`65-…:52-74`）：CPU 8 线程、stage1 d128/GGAG/3.98M、词表 7133、lnV 8.872、chunk 8192 token、种子 0；语料 `D:\语料\zh_clean\clean_c.jsonl` 头部 2000 篇训练 / 200 篇留出。梯度基线（五节）：stage1 2.0M token / 1273 s / 留出 4.78；stage2 d256/GGGAGGGA/13.18M、2.66M token / 5662 s / 留出 4.70（被停在 5250 步）。
- 64 号（`64-…:128-130, 259-296`）：中心化状态 h、`D=20000`、`W_r~N(0,1/d)`、`d=2048`（此处按报告原文），绑定 `⊛` 为循环卷积或随机符号逐元素乘；24 个相邻位置对 + 9 个答案自环 = 33 对；联合伪逆 `M=Φᵀ(ΦΦᵀ+λI)⁻¹A`（日常类版 λ=λ_rel·mean(diag(ΦΦᵀ))，λ_rel 0–1 六档）；写律扫 60 遍每遍残差降幅 <1% 停。各项读数见上。
- 43 号（`43-…:42-67`）：15 条条件分 A–F 六组；`43-…:121-142` 的零空间计算：前向钩子取 w,g,w2,silu(w1x)，对 V_cell 雅可比 `J=coef·(W2⊙s1)`；1009 共享格聚合后秩 256 满秩。
- 67 号参数：无固定常数；`η=0.5` 仅是受伤例子的学习率，不是算法常数（`67-…:398`）。

### 3. 可直接跑的复算

```python
# 仅依赖 numpy；复算 67 号 §2 与 §6 的固定键兼容性和单新键保旧写入
import numpy as np

def joint_ls_residual(K, V):
    # K: d×n, V: m×n；最小平方残差应等于 ||V(I−K⁺K)||_F
    W = V @ np.linalg.pinv(K)
    return np.linalg.norm(V - W @ K), W

def constrained_new_key_write(W0, Ko, kn, vn):
    # 67 §6: P_o = K_o K_o^+；k_perp=(I−P_o)k；r=v−W0 k；ΔW=r k_perp^T / ||k_perp||^2
    P = Ko @ np.linalg.pinv(Ko)
    kp = (np.eye(Ko.shape[0]) - P) @ kn
    r = vn - W0 @ kn
    den = float(kp @ kp)
    if den < 1e-24:
        return W0.copy() if np.linalg.norm(r) < 1e-12 else None
    return W0 + np.outer(r, kp) / den
```

`code/proj-ext-research/life/life/train/writelaw/solvers.py` 是写律训练器真实求解器（联合伪逆/矩阵自由截断共轭梯度），`driver.py` 是训练驱动，`model/model.py` 是绑定读出（见 65 号 §〇 第 1 点）。完整实验脚本与回执在 `D:/研究/tmp/{wltrain_work,hdac_work,...}`（未入库）。

## ★ 参考了什么（对应 frontmatter 的 `references`）

以下出处均来自所读报告原文；frontmatter 的 `references` 列了可直接定位的文献与文档。
- 64 号/65 号自研理论：依据 00 号入口、41/43/49/51/52/60/63/64/65/66/67 号内部推导与实测；35B 编译与权重来源为 `C:/权重研究`、`D:/权重研究_dump`（本卡未实地核验这些外部路径）。
- 33 号直接核一手：Dohare et al. arXiv:2306.13812v3（Nature 2024 s41586-024-07711-7，loss of plasticity / continual backprop）；Zyphra arXiv:2606.24752v1；OML Javed & White arXiv:1905.12588v2；Grazzi ICLR 2025（delta state-tracking，parity 需 β>1）；Memory Layers（Meta 2024）、Gerstgrasser 2024、Jelassi 2024、Shumailov Nature 2024、Willkomm 2026、Greff 2020 等（详见 `docs/33-…` 附录 A）。
- 35 号直接核一手：Lake & Baroni 2023 Nature 623:115–121 / DOI 10.1038/s41586-023-06668-3（MLC，10 万 episode、约 140 万参数）；Power et al. 2022 arXiv:2201.02177（Grokking）；Nanda et al. 2023 arXiv:2301.05217；Olsson 2022 induction heads；Chan 2022a；Schaeffer 2023；Willkomm 2026；Dziri 2023；Zhang 2023 等（详见 `docs/35-…` 附录）。
- 63 号生物参照：McClelland 1995、Kumaran 2016、CLS-ER arXiv:2201.12604、DG 模式分离 arXiv:2301.05387、BCM/MESU 等（`docs/63-…:51-66`，具体 arXiv 号见原文）。
- 65 号/66 号证书来源：`D:/试验/verify/theory_certificates.json`；31/30/25 号对 Zahid 2023 等学习理论下界的引用见对应原文。

## ★ 完成了什么（状态 + 可复算读数）

**总体状态**：研究进行中、大量机制验证与证伪并存；`00-…:60-75` 自列「站住的 / 没站住的」。以下只列有出处读数，不代表整体目标达成。

| 项 | 实测读数（出处） |
|---|---|
| 编译身体（35B 写律编进自研架构） | 160 原语；留出文本 top1 **0.5039**（903 位置），与 35B 逐位一致；open 生成 10/10 通顺切题（`00-…:62`；`49-…:300-303` V19/V20，top5 0.6988） |
| 经历改变后果最小闭环 | 坏→全降 ∧ 顺→不全降 ∧ 无经历→恒 1 通过；**后果文本是脚本写死三例（alive_core.py CASES），只到机制层**（`00-…:63`） |
| 反馈闭环（旧 s2） | 矛盾后果对应说法↓ 0.22/0.01/0.06，顺不↓（5.49↑），零对照=1；好坏由自身表示判 AUC 0.806（`49-…:312` V26）；但编译身体 V37 负结果（`49-…:328`） |
| 学会且不忘 | 44 号 s2 首次过（60 轮 9/9 事实、9/9 反事实、10/10 日常、0/10 漂移；`49-…:311` V25）；**在编译身体未复现**；60 号教 9 事实净破坏（出生 7/9→教后 6/9，核心塌到一成；`00-…:69`）；54 号 52 调制开/关可复现 9/9+10/10+0/10（`54-…:68-71`） |
| 省算力 | 静态三路 56/58/59 全证伪；现比 35B 原版慢 2 倍（5.77 对 11.40 字/秒；`00-…:70`）；专家 PKM 仅 L39 保能力且不省反慢（`54-…:22-27`） |
| 高维联想核 64 号 | 单遍写律连续特征残差 0.57–0.96（败），联合伪逆 1e-6；绑定+算子 9/9（R35）、8–9/9（m35）；异前缀 150/180；日常类旧句范数 5–15%、B 族 126/180；旧句仍堆同答案 89/140；流动靠答案自环；解析读 2.95%/写 4.43% 算力 |
| 写律从零训练 65 号 | 写律各臂留出 12.042–12.976 全不如不训练 9.355；梯度 192 步 6.526（55.8 s）；2M token 仍复读；训练器自检 4 条未过 |
| 52/PKM 54 号 | 块 1 已施工，143 passed（3 deselected）；T1 组级 ρ=0.927、逐格 0.426；T2/T3/T4 过；块 2 全 40 层 PKM top1 0.093 塌，仅 L39=0.4961 保能力但不省算力 |
| 63 号持续变强 | 被复习旧 d_old +0.5~+1.1、未复习 −0.32~−0.45（已量）；覆盖率 17%；方子为理论外推，P9 未完成教学轮、笔记本全负 |
| 分形自查（00 §六·五） | 真实专家谱指数 −0.261±0.040（R²0.881）vs 打乱 −0.178（R²0.778）；结构自相似子块余弦 0.748/0.569 vs 打乱 0.665/0.460（弱自相似）；真实只在头几个方向高于随机体；「跨尺度指数不变」作废 |
| 高维摊开/时间维（00 §六·六至§六·十） | 按位置摊开同事实 cos 0.56/0.54 对同句式不同事实 0.17/0.19（末位键次序反了）；实体读出键 m35 154/180；变化集键 m35 79/90；指数核 γ=32 80/90 但特征近乎正交（cos 0.0001）⇒ 近查表、线到此为止 |
| 高维叠加耦合（00 §六·十一） | 满列秩时精确写入 iff `V=VK⁺K`；杠杆平均 `rank(K)/n`，随机目标期望残差 `1−h_i`/`mσ²(1−rank/n)`；Welch 只给平均下界（s2 5393/256→20.0664 等）；不推出门的必要性 |
| 权重证据边界（00 §六·十一） | WEIGHT_SOURCE 911/911 张量覆盖 vs 分项合计 993 差 82（HC_Combine）；25/25 局部对拍只覆盖四类原语特定层（rel 0.0036–0.0200），不等于整机/长程/学习能力等价 |

**本卡抢救产物（2026-12-18 实测）**：根目录 `*.md` 66 个（1,495,076 B）全部逐字复制到 `code/proj-ext-research/docs/`；另复制 4 个 README（life、life/checkpoints、handoff、tmp）和 13 个核心源码/内核文件，共 **83 文件 / 1,725,641 B / 70 md**；逐文件 SHA-256 与原件比对 **0 mismatch**（清单 `_SALVAGE_MANIFEST.json`）。

## 到哪一步（事实层）

2026-12-18 用 PowerShell `Get-ChildItem -Force -Recurse` 实测：
- 总计 **2,878 文件 / 521 目录 / 63,049,919,606 B（58.72 GB）**；顶层 mtime 2026-12-12 19:35。
- 顶层分布：`life` 401 文件 / 58,611,347,010 B（54.59 GB）；`evidence` 418 / 2,532,602,362 B（2.36 GB）；`tmp` 616 / 1,354,824,643 B（1.26 GB）；`archive` 1,239 / 547,838,590 B（0.51 GB）；`handoff` 22 / 461,773 B；`tools` 116 / 1,350,152 B；根目录 md 66 个 / 1,495,076 B。
- `life/` 体量主要是权重：`life/checkpoints/compiled_35b_self/` 下 `weights.pt` 与 `initial.pt` 各 16,383.5 MB、`weights_int8.pt` 与 `initial_int8.pt` 各 11,377.8 MB；其余 `s1_d256…s5_d256/s3b_d256/s4b_d256` 各约 49 MB `weights.pt`。这是**旧 LifeModel 实现与训练/编译产物**，不是纯文档目录。
- 已抢救：`code/proj-ext-research/` 共 84 文件（含 manifest）/ 1,725,641 B（不含 manifest）；其中 70 md + 13 代码/内核 + manifest。`code/` 下路径镜像 `D:\研究` 内相对层级。
- 来源：`D:/研究/README.md`、`00-…`、`life/README.md`、目录实测；未在 D:/权重研究_dump 等外部路径取证。

## 怎么重新做出来 / 怎么重新拿回来（SCHEMA §8.1「可还原」）

1. **读顺序**：`docs/00-总索引…`（§一目的、§二方向、§三站住/没站住、§四判据、§六·五至十二最新实测）→ `docs/67-统一连续算法纯推导…`（§0–§7、§10）→ `docs/66-…`（零件总账）→ `docs/49-…`（否定链/现行 V1–V38）→ 按需要 `docs/64/65/54/60/63/43/51/41/33/35`。
2. **重建理论口径**：用本卡「关键代码」的 numpy 片段复算固定键兼容与保旧单新键闭式；用 67 号 §5 公式与 §4 行为等价定义写判据。若做高维叠加工作，必须按 00 §六·十一 的**期望/杠杆/跨键平均**口径报数，不得把有限随机样本当逐键下界。
3. **重建旧 LifeModel**：从 `code/proj-ext-research/life/life/` 的 13 个文件出发只能读核心逻辑；要运行需补齐原 `life/life`（model/run/train/compile/gpu/tools 全部）与 Rust `store/`，恢复 `life/checkpoints/s2_d256` 等权重和 `vocab.json`，依赖 PyTorch、Rust cargo 与 GPU 环境。原文命令见 `life/README.md:6-12` 与 `life/checkpoints/README.md`（`python -m pytest`、`python -m pytest -m slow`、`cd store && cargo test --release`、`python -m life.train.run_train --stage N --init checkpoints/<上一门> --out checkpoints/<新名字>`）。完整运行树与权重**不在知识库**，只能从原项目或备份获得。
4. **重建实验数据**：`evidence/`、`tmp/` 未进库；对应脚本和回执只能回原目录取。若已删原目录，读原文公式/参数重新采集语料/重训，不保证复现原随机数；已知重建线索：54 号专家关联（5.36 GB `expert_assoc`）可用 `collect_expert_assoc.py` 从 `D:/权重研究_dump/activations_native_20261208` 与 `qwen4_int8_mmap` 重采（`docs/54-…:3`）。

## 关键代码（自足性要求，SCHEMA §8）

内联（据 67 号 §2/§6/§10 重写的最小复算，非原项目脚本）：

```python
import numpy as np

# 1) 固定键线性映射的联合最小平方与精确兼容性
def joint_fit(K, V):
    # K: d×n, V: m×n
    W = V @ np.linalg.pinv(K)          # W* = V K^+
    resid2 = np.linalg.norm(V - W @ K)**2
    compat_gap = np.linalg.norm(V - V @ (np.linalg.pinv(K) @ K))**2
    return W, resid2, compat_gap        # 精确兼容 iff compat_gap≈0 (V=VK^+K)

# 2) 保旧键读出不变的受约束最小范数写入（67 §6）
def constrained_write(W0, Ko, Vn, Kn):
    P = Ko @ np.linalg.pinv(Ko)         # 旧键列空间投影 P_o
    Knew_perp = (np.eye(Kn.shape[0]) - P) @ Kn
    R = Vn - W0 @ Kn
    dW = R @ np.linalg.pinv(Knew_perp)  # ΔW* = R K_{new|old}^+
    return W0 + dW                     # 残差 ||R(I−Knew_perp^+ Knew_perp)||^2

# 3) 单新键闭式（ΔW k_o=0 且 ΔW k_n=r）
def write_one_new_key(W0, Ko, kn, vn):
    P = Ko @ np.linalg.pinv(Ko)
    kp = (np.eye(Ko.shape[0]) - P) @ kn
    r = vn - W0 @ kn
    if np.linalg.norm(kp) < 1e-12:
        return W0 if np.linalg.norm(r) < 1e-12 else None
    return W0 + np.outer(r, kp) / float(kp @ kp)

# 4) 受伤例子的一步预测修正（η=0.5 只是演算）
def hurt_example():
    W_pred, eta = 0.0, 0.5
    p = [W_pred]
    for observed in [1.0, 1.0, 0.0]:
        W_pred = W_pred + eta * (observed - W_pred)
        p.append(W_pred)
    return p  # [0, 0.5, 0.75, 0.375]
```

原文件位置：实际实现见 `code/proj-ext-research/life/life/model/{model,memory,gdn,config}.py`、`run/{life,sleep}.py`、`train/train.py`、`train/writelaw/{solvers,driver}.py`、`core/{model,life}.py`、`compile/compile_35b.py`、`gpu/kernels_resident.cl`。完整原文见 `code/proj-ext-research/docs/67-…`（盒式公式在 8–20 行）、`docs/54-…`、`docs/65-…`。

## 坑与教训

- **手段别当目的**：能量账/死亡/存活被 12-12 撤回为生命之根（`66-…:218-225`）；35B 移植只是跳过训练的手段；查表命中、结构计数、loss 下降、测试绿都不是能力（`00-…:8, 25, 82`；`49-…:283-285`）。
- **写律不是万能**：单遍顺序写律在连续随机特征上不收敛（残差 0.57–0.96），联合伪逆才是最小范数不动点；而 tied 读出下写回会破坏输入嵌入（65 号），笔与字典分离后才可能不互斥（`66-…:34`）。
- **局部目标已否**：纯局部 Hebbian/局部预测误差无法形成合取与远端信用（`65-…:81`，`66-…:36,73`）；延迟信用 λ=0.5、k=8 只剩 1/256（试验证书）。
- **不要把支持方案写成算法证明**：Welch 界只是平均几何下界；64 号提升来自绑定多给实体状态，不是算子本身更强；日常类压低旧句同时压低真说法（126/180）；流动靠答案自环。
- **零空间与容量**：43 号在共享格值空间零空间=0；51 号 B 的投影在参数梯度空间是另一个问题（不可混）；「回放是保持的必要条件」（试验有对照：无回放 7.80 vs 25% 回放 3.02）。
- **量具风险**：R9 同进程读数污染；64 号两次提取约 10–20% 句子状态差 1e-2；「单种子结论不可靠、需冻结」（40 号）；`d_old≥0` 错判据（00 §四；63 §〇）；43 号 C3 在共享格值空间零空间为 0，与 51 号参数梯度空间的投影不是同一空间。
- **失败/证伪归档但不冒充已证**：`49-…` 记录多处先立后撤（三轴、共享基底、线性压缩、轨迹 FFN 等）；引用旧数前先看是否被否定。
- **知识库与旧项目边界**：`00-…:232` 纪律「别动 D:\幻梦 及其 README」；本卡只读源目录、只向 D:\知识库 写入。

## 待办 / 可清理项

- 研究缺口（00/66/64/65 自列）：T5 长程未跑；T1 逐格 ρ 未达 0.5；压力→生长未接通；门怎么训练、训练后相交处选对率未验；绑定+连续算子未在 `life/core`（笔已分离）上验写律；D 更大/稀疏特征/实体性方向多状态未验；K1–K10 外部尺子未量过自己的模型；真实权重的函数级自相似、09 号分层记忆、层间同写律未验；显卡上算子耗时未测。
- 待清理建议（仅建议，不执行）：`D:\研究` 58.72 GB 中约 54.59 GB 是旧 `life` 及大权重产物，且 66 篇根文档和核心代码已抢救；若用户要释放磁盘，优先单独评估/dump `life/checkpoints/compiled_35b_self` 四份约 55 GB 权重与 `evidence/tmp/archive`（约 4.13 GB），但本卡判 **partial**（未复制权重/回执，重建路径未验证），**不建议直接整目录删除**；删除前需用户明确授权并先决定权重是否保留/另存。
- `handoff` 三份时间线（约 418 KB）与 `tools/verify_*.js` 等未复制进库；若要求完全可还原，需补搬或确认不再需要。
