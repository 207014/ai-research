---
id: proj-ext-emergence
references:
  - D:/智能涌现/README.md:8
  - D:/智能涌现/FREEZE.md:4-5
  - D:/智能涌现/RULES.md
  - D:/智能涌现/M3_FINAL.md
  - D:/智能涌现/M4A_NOTES.md
  - D:/智能涌现/M4B_NOTES.md
  - D:/智能涌现/M5_IMPLEMENTATION_VALIDATION.md
  - D:/智能涌现/M6_MATERIAL_ECOLOGY_GATE.md
  - D:/智能涌现/M6_THEORY_AUDIT.md
  - D:/智能涌现/M6_REACTION_WORD_V3.md
  - "《培养皿》总执行规约 v1.0 的正文未在扫描范围内出现；外部论文/仓库未记录"
title: 智能涌现《培养皿》——五条原始规则长出的细胞团簇，Stage 1 是 CPU 黄金参考
type: project
status: active
created: 2026-11-01
updated: 2026-12-18
summary: "《培养皿》人工生命实验场：五条原始局部规则+8000步演化。M0–M5 已通过（M3 27/27、M4A 11/11、M4B 58/58、M5 35/35）；M6 理论 12/12 通过且引擎/观察器/长跑代码已在（无最终门禁结论）。Stage 1 CPU 是黄金参考；仍活跃 ⇒ keep。"
tags: [人工生命, 培养皿, 涌现, CPU黄金参考, GPU parity, Taichi]
source_paths:
  - D:/智能涌现
  - D:/智能涌现/README.md
  - D:/智能涌现/FREEZE.md
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 12
  notes: "2026-12-18 复读：README.md 全文(362 行 / 35,748 B)、RULES.md 前 160 行、FREEZE.md、M3_FINAL.md、M4A_NOTES.md、M4B_NOTES.md、M5_IMPLEMENTATION_VALIDATION.md、M6_MATERIAL_ECOLOGY_GATE.md 前 90 行、M6_THEORY_AUDIT.md 首段结论、M6_THEORY_ERRATA.md(只读标题/结论)、M6_REACTION_WORD_V3.md(只读标题/状态)、M1/M2 由 README 转述；并实测目录体量、alife 最近文件、git log/status。未读 CNO_V1_THEORY.md 全文、各 M*_VALIDATION 的全文与 alife/gpu 实现正文 ⇒ read_level 仍 partial"
deletion_readiness: keep
what_would_be_lost: "**仍在用**：2026-11-01 的 git log 最新为 3e2be1f『Make M6 longrun load-safe and observable』，工作树有大量未提交修改（M6 引擎/内核/观察器）；`stage1-cpu-frozen` 是所有后续 GPU 版本必须复现的科学结论基准 ⇒ 删掉就没有对照锚。实测 D:/智能涌现 8,372 文件 / 1,512,639,054 B / 1.41 GB：`results/` 519 文件 808.2 MB、`.venv-gpu` 7,362 文件 617.9 MB、`alife/` 151 文件 1.4 MB、`tests/` 108 文件 1.5 MB、`tools/` 29 文件 0.2 MB、`.git` 165 文件 13.0 MB。若删还会永久失去：(1) `results/` 内 Stage 1/M1–M6 的原始读数与图像；(2) `CNO_V1_THEORY.md`(43,314 B)、M5/M6 等文档全文与 `M6_THEORY_ERRATA.md`(57,018 B) 的细节；(3) `alife/gpu/` 的 GPU 内核（cno_* 与 m6_*，如 cno_kernels.py 60,023 B、cno_engine.py 31,019 B、m6_engine.py 31,029 B、live_view.py 65,092 B）—— 本卡只抢救了原 CPU 侧 6 文件 + 新文档快照 10 文件 171,412 B。"
salvaged_code:
  - code/ext-emergence/engine.py
  - code/ext-emergence/world.py
  - code/ext-emergence/particles.py
  - code/ext-emergence/config.py
  - code/ext-emergence/run.py
  - code/ext-emergence/FREEZE.md
  - code/ext-emergence/docs_202611/README.md
  - code/ext-emergence/docs_202611/RULES.md
  - code/ext-emergence/docs_202611/M3_FINAL.md
  - code/ext-emergence/docs_202611/M4A_NOTES.md
  - code/ext-emergence/docs_202611/M4B_NOTES.md
  - code/ext-emergence/docs_202611/M5_IMPLEMENTATION_VALIDATION.md
  - code/ext-emergence/docs_202611/M6_MATERIAL_ECOLOGY_GATE.md
  - code/ext-emergence/docs_202611/M6_THEORY_AUDIT.md
  - code/ext-emergence/docs_202611/M6_THEORY_ERRATA.md
  - code/ext-emergence/docs_202611/M6_REACTION_WORD_V3.md
---

## 是什么

`D:\智能涌现` 是《培养皿》人工生命实验场（v0.2）。设计宣言（`README.md:3-6`，原文）：

> 这里没有细胞、没有膜、没有神经元、没有适应度函数。只有**五条原始局部规则** + 一场持续 8000 步的演化。细胞、团簇、多细胞、生态振荡都是**观察结果，不是程序对象**。

> 这是对你那个想法的工程回答：**不设计智能，而是设计一个能让"活着"这件事自己出现、自己维持、自己演化的实验场。** 本版本只做到"原细胞样团簇"这一层；神经和智能在路线图里，有验收标准，但**没有被实现，也不承诺会出现**。

⇒ 这条"**不设计智能**"的定位是本项目最重要的方法论约束：**涌现结果不能反过来被写成程序对象**。

## 到哪一步（事实层）

**两个冻结 tag，职责不同**（`FREEZE.md:1-8`）：

| tag | 指向 | 含义 |
|---|---|---|
| `stage1-frozen` | commit `91f368a`（2026-10-31 16:00:08） | 纯 Stage 1 快照：五条原始规则、20 条左右测试、Stage 1 正式结果与消融结果，用于历史对照 |
| `stage1-cpu-frozen` | 本文件所在提交（含 Stage 2A 可选 R6 代码，`transfer_tau=0` 默认关闭） | **CPU 黄金参考（golden reference）**：以后 GPU 版**必须复现它的科学结论**；规则部分不再修改，只允许修 bug（单独提交并说明） |

两者的 Stage 1 行为**逐位一致**（`transfer_tau=0` 时 `_transfer_contact` 整段不执行、不消耗 RNG；`python -m alife.run stage2a` 的 `freeze_ok=true`、`freeze_diffs=[]` 即此项校验）。

**冻结纪律（四条，`FREEZE.md:15-19`）**：

1. CPU reference **不新增生命机制**；Stage 2A/B/C、Stage 3 已按 v1.0 降级为未来可选实验，当前不继续开发。
2. 新功能（GPU 版、开放遗传）只能放在新目录/新模块，**不得改动 CPU `alife/engine.py` 的世界规则**。
3. **生物灭绝不是程序崩溃**：程序 crash 可从 checkpoint 恢复；`alive_count == 0` 记 `EXTINCTION`，**不允许自动复活旧种群**。
4. **不预先写死未知工程参数**（世界尺寸、MAX_PARTICLES、world 数量、checkpoint 间隔、f32/f64 方案、genome 上限、内部状态数量）；**必须测量后决定并写进文档**。

**主线进度**：README.md（mtime 2026-10-31）自身只写到「M0 完成→M1 完成→M2 完成→M3 进行中」，其后同目录新增的 `M3_FINAL.md`、`M4A_NOTES.md`、`M4B_NOTES.md`、`M5_IMPLEMENTATION_VALIDATION.md`、`M6_*.md`（mtime 2026-11-01）把主线推进到 **M0–M5 通过、M6 理论通过并已实现/长跑**。按新文档为准：

- **M0**：冻结 CPU Stage 1；冻结时 21 条测试全绿（现 25 条）；Stage 1 正式与消融结果在 `results/`。
- **M1（已完成）**：Taichi/Vulkan GPU 化（硬件实测 AMD RX 6800 XT、Windows 11 Pro 22631、Python 3.10.11、Vulkan Instance 1.4.357）；M1 全量复验通过（`M1_GPU_VALIDATION.md`）。
- **M2（已完成）**：长期运行基础设施（下方「★ 完成了什么」节）。
- **M3（已通过，`M3_FINAL.md`）**：开放遗传。M3C 预注册 9 regimes×2000 步 screen 全部 9/9 过 basic viability，再 9 regimes×seeds 1/2/3×8000 步 = **27/27 完成**；basic viable 27/27；曾出现 actionable genome word 26/27；全部状态有限 27/27；能量非负 27/27；genome 长度合法 27/27；观察到最短 6、最长 25、触 `genome_max_words=64` 0/27；终末人口 1679..6000。验收：9-regime screen 完整保存、非零信息成本世界可存活、长度同时出现 <8 与 >8、actionable word 进入真实存活种群、无数值越界、全部 Phase-B 按原参数完成、M3A/M3B/M2/Stage1 回归全绿。
- **M4A（通过，`M4A_NOTES.md`）**：每个有效 genome 位置对应一个持续内部状态槽，维度随 genome_len 增长；`source 9` 读、`destination 28` 写；word 高 6 bit 是有符号相对偏移 `[-32,31]`，target=当前位置+offset，越界读 0/写忽略；同一步所有 word 只读 `state(t)`，写入累计 delta 后统一提交；状态限 `[-1,1]`、不写时不清零；写入成本 `persistent_state_write_cost_per_unit * abs(state_new−state_old)`；新生子代状态全 0；checkpoint v3 兼容；专项 **11/11**，完整 GPU 套件 44 passed，live viewer 4 passed，CPU 旧套件 29 passed / 8 skipped。
- **M4B（通过，`M4B_NOTES.md`）**：新增 `persistent_substrate[x,y]∈[-1,1]`，不扩散、不衰减、只能读/写当前位置；`source 10` 读旧值、`destination 29` 写请求；同格请求确定性求和后 clamp，每个个体按自己的 `abs(请求)` 付费；不直接增资源/挡伤害；checkpoint v4 兼容 v1–v3；最终专项 15/15，完整 GPU 套件 **58/58**，CPU 旧套件 25/25。
- **M5（通过，`M5_IMPLEMENTATION_VALIDATION.md`）**：反应扩散 → 统一组合物理：整数构造物质量子+自由能、局部碰撞/压缩/机械损伤、动态 bond、bond 信号/有损能量流、以局部构造替代 `theta→divide`、`NASCENT` 有限带宽复制、多模板遗传、reaction-v2 64-bit、可增长 genome、持续内部状态、持久 substrate、通用局部化学场。M5 专项 **35/35**，完整 GPU 历史套件 **93/93**，CPU 旧套件 25/25；M5 checkpoint 与 M1–M4 分离，损坏被 SHA256 拒绝，旧 M4 元数据明确拒收。
- **M6（理论通过 12/12，工程已实现，未找到最终门禁 PASSED 报告）**：`M6_THEORY_AUDIT.md:11,31` 写「M6 理论门禁通过，可以冻结后进入工程实现」「M6 通过理论审计 12/12」，并说工程仍须逐项做数值守恒/确定性/checkpoint/observer/回归。实盘 `git log` 有 4175bf3→3e2be1f 等 M6 提交（最新「Make M6 longrun load-safe and observable」），`alife/gpu/m6_*.py` 已建（m6_engine 31,029 B、m6_engine_kernels、m6_contact_kernels 29,145 B、m6_ecology_kernels 24,736 B、m6_observer 6,046 B、live_view 65,092 B 等），`results/` 已有 m6_e9/e10/e11/e13/long/structure 等 7 个 run 目录与 31 个 M6 测试文件。**但本卡没有读到「M6 最终门禁 PASSED」文档；不要把理论通过/代码存在/长跑有文件写成 M6 已通过**。M6 增补的是现实物质生态：可变质量身体、死亡能量/物质进入营养闭环、接触界面的通用物质流、bond 传物质等（`M6_MATERIAL_ECOLOGY_GATE.md`）。

**注意**：`README.md:11-13` 的 2026-10-31 状态「M3 进行中」已被上表取代；`git status` 2026-12-18 实测有大量未提交修改（M6_REACTION_WORD_V3.md、m6_*、live_view.py 等），说明 M6 仍在演进。`Stage 2A/2B/2C/Stage 3` 仍是未来可选、已暂停。

## ★ 完成了什么（状态 + 可复算读数）

**GPU parity 的验收数字（本卡最重要的可复算读数，`README.md:29-40`）**：

- **GPU-1 化学场**（`alife/gpu/{kernels,fields}.py` 只搬运 CPU `world.py` 的公式，不新增机制）：判据用**绝对误差**（避免 marker 衰减导致相对误差虚高）：grid=192/100 步 → resource 5.96e-8、marker 8.66e-8、grad 5.92e-8、damage 2.33e-10；**1000 步长跑** → resource 5.96e-8、marker 9.17e-19、grad 5.92e-8、damage 2.33e-10（**误差不随步数发散**）；grid=512/50 步 → resource 5.96e-8、marker 2.33e-7、grad 5.95e-8、damage 2.33e-10（全部 PASS）。
- **速度（只是场更新，不是完整 Stage 1）**：192 网格 CPU 557–736 steps/s vs GPU 5415–5676（中位 ≈9.9×）；512 网格 CPU 70–72 vs GPU 4902–5490（≈76.5×）。**诚实标注**：192 网格 CPU 计时波动大，独立复验 8 次为 542.6–1088.2 steps/s ⇒ **看区间不看单点**；此前记录的"2235 steps/s、2.34×"**不可复现，已作废**。
- **GPU-2（粒子读取局部场）**：SoA 把粒子状态搬上 GPU，读值规则与 CPU 完全相同（`int` 截断 + clip）；1219 个存活粒子 alive 不一致 0、格坐标不一致 0（f64 位置也 0）、读值误差 resource 5.96e-8 / marker 7.29e-9 / damage 2.32e-10。
- **GPU-3/4/5**（趋化+移动、摄取/分泌/成本/损伤、死亡置位）：noise=0 一步结构 parity → 速度误差 1.08e-7、位置 1.51e-5、能量 5.30e-8、资源 1.47e-7；clamp 通过、同 seed 确定性通过、统计等价（速度均值相对差 3.7%、std 10.3%）。
- **全规则上 GPU（EngineGPU v2，无每步 host 记账）**：500 步同 seed 对照，种群相对差平均 1.4% / 最大 3.3%，终末资源 33752 vs 33742；速度 192 网格 GPU 459.0 vs CPU 196.6（**2.3×**）、512 网格 GPU 509.8 vs CPU 21.1（**24×**）；同 seed 两次运行状态逐位一致。
- **M2 长期运行**：连续 `0→80` 与 `0→31→checkpoint→新进程→80` 的持久状态**逐字节一致**；checkpoint 带 SHA256 + 临时文件 + 原子替换（半写文件不会覆盖上一份完整 `latest`）；**真实进程强杀** step 150 后新进程从 **150** 接上并跑到 600；**生物灭绝永久终止，不从旧 checkpoint 复活**；多世界 seed 41/42 各自完成 250 步；M2 后 GPU suite 8 passed、主 suite 25 passed / 5 skipped。

**★ f64 实测结论（跨项目可复用的硬件事实）**（`README.md:33`）：Vulkan 后端 `ti.f64` **只有存储 dtype 是 float64，算术实际按 f32**（`16777217→16777216`、`1/3` 变成 f32 值）⇒ **动力学用 f32，能量账本必须由 CPU f64 复核或定点账本**（同结论另见 `topics/alife-gpu-taichi-vulkan-f32-ledger`）。

**工程改动不改变动力学的判据（`FREEZE.md:10-13`）**：① 空槽位池（最小堆）改造后默认配置 stage1 seed0 8000 步 `frozen_diff = 0`（final_pop 1617、max_cluster 209 完全一致）；② 工程上限配置化 + 多世界 CLI，默认值不变 ⇒ 默认实验仍与冻结基线逐位可比，**放大后的运行是新实验，不可与冻结结果逐位比较**。

## ★ 怎么实现（方法、命令、参数、阈值）

**五条原始局部规则**（`RULES.md §2`，全部只写局部作用，不写细胞/膜/神经元/适应度函数）：

| 编号 | 规则 | 机制（实现落点） |
|---|---|---|
| R1 | **局部性** | 粒子只能读所在格的场、只能影响邻域（`engine.step` 全程只用粒子所在格场值） |
| R2 | **能量流与死亡** | 资源场注入能量，粒子吸收并付维持/运动/分泌成本；付不起就死、剩余能量耗散（`engine.step` 步骤 1/3/6/8） |
| R3 | **复制与突变** | 能量超过 `theta` 就分裂；基因组复制并按突变率变异（`particles.inherit_and_mutate`，步骤 9） |
| R4 | **化学场** | 粒子分泌自身标记（0..C−1），标记扩散+衰减形成有特征长度核（`world.Fields.diffuse_markers`，步骤 2） |
| R5 | **暴露遮蔽** | 损伤只作用于暴露粒子；暴露度随 3×3 邻域粒子数与自身标记浓度下降（步骤 7）；化学遮蔽 `own/(own+1.5)`，接触遮蔽 `nb/(nb+2.0)`，`nb`=3×3 粒子数 |

**能量账（硬约束）**：`初始储能+累计注入−累计耗散=资源场总和+活粒子能量`；Stage 1 实测相对误差 2.1e-15 / 9.3e-15 / 6.7e-15，测试断言 <1e-9。`RULES.md §3` 的 Stage 1 基因组只有五个可遗传连续量：`w[F]∈[-4,4]`（F 个场梯度趋化响应，通道 0=资源，1..C=标记）、`marker∈{0,1,2}`（分泌标记种类）、`u∈[0.0005,0.02]`（摄取率）、`theta∈[0.05,5]`（分裂阈值）、`sigma∈[0.0005,0.3]`（突变率）。位置、能量、年龄、pid、谱系是状态不是基因。实现细节：子代位置抖动 σ=0.35 格；marker 突变率 0.01/次复制；资源/损伤斑块 Gaussian σ=G/32、G/16，wrap 边界；初始资源=目标场×`init_resource_frac`（默认 1.0）；容量 `n_max=6000` 满则停止分裂；验收阈值 30 粒子/300 步/50%/1.5/20 粒子全部在 `Config`。`R6`（Stage 2A 接触能量转移 `T_ij=τ·contact·max(E_i−E_j,0)`、`τ=0.005`、λ=0.1）默认关闭，`transfer_tau=0` 时与 `stage1-frozen` 逐位一致。

**观察契约（写死在 `alife/observe.py`，不是规则、不改演化）**：团簇=占据网格的 8 连通分量（环面接缝并查集合并）；大团簇 ≥30 粒子；标记富集比=团簇内多数标记平均浓度 ÷ 团簇外环（wrap 膨胀 3 格、去团簇本身）平均浓度；原细胞候选=≥30 粒子 + 300 步后原团簇 ≥50% pid 落在**同一个** ≥20 粒子团簇 + 富集比 ≥1.5；候选事件数 vs 唯一候选数（按 pid 重叠 ≥50% 合并）；局域化分裂=分裂时父粒子 3×3 邻域**粒子数**≥5 的分裂占比；分群 assortment=粒子 8 邻域同标记占比 vs 随机混合 `Σ(标记频率²)` 零模型。

**GPU 与后续阶段实现**：主实现 `alife/gpu/` 用 Taichi/Vulkan（`ti.f64` 只存储 f64、算术按 f32 ⇒ 动力学 f32、能量账本由 CPU f64 复核/定点）；M1 的 `EngineGPU v2` 把场/粒子/移动/代谢/损伤/死亡/分裂/突变/空槽回收全部放 GPU、无每步 host 记账；checkpoint 带 SHA256 + 临时文件 + 原子替换；M2 后 `EngineGPU` 可重复恢复且灭绝不从旧 checkpoint 复活。M3 把 genome 变成可变长不透明 32-bit 序列，支持 point/insertion/deletion/segment duplication 并计真实复制/执行成本；M3B 给每个 word 最低层反应 `dst += gain*tanh(src+bias)`，可读当前局部资源/损伤/自身 marker/梯度/能量，经 8 个每步清零的 scratch 槽顺序组合并调制移动/摄取/分泌（M3B 无跨时间状态）；M4A `source 9/dest 28` 进入持续内部状态；M4B `source 10/dest 29` 进入持久局部 substrate（不扩散/不衰减/只当前位置）；M5 把单粒子复制改成「整数物质+局部构造 NASCENT→有限带宽复制→多模板→动态 bond」；M6 理论门禁再补可变质量身体 / 死亡储能营养 / 接触界面物质流 / bond 传物质。

**文档给出的复现命令**：`python -m alife.run smoke`、`python -m pytest tests`、`python -m alife.run calibrate`、`stage1`、`ablate`、`stage2a`；GPU 在 `.venv-gpu\Scripts\python.exe` 中跑 `gpu_test.py`、`tools\gpu_parity_fields.py --grid 192 --steps 100 --bench 300 --reps 3` 等；GPU 测试 `python -m pytest tests/gpu -q`（M4A 44 passed、M4B 58 passed、M5 93 passed）。本卡没有执行这些命令（只读整理）。

## 坑与教训

1. **"看起来不可复现的单点读数"必须自己作废**："2235 steps/s、2.34×"就是被独立复验推翻的例子 ⇒ 性能数字一律给区间与复验次数。
2. **绝对误差 vs 相对误差**：marker 会衰减，用相对误差会把误差算虚高 ⇒ 冻结判据改用**绝对误差** `max|GPU−CPU| < 1e-6`。
3. **"灭绝"与"崩溃"必须分开建模**：崩溃可恢复，灭绝不可复活（`FREEZE.md:17`）。
4. **参数不许预先写死**（`FREEZE.md:19`）—— 必须先测量再决定并写进文档；这是"不许用常识填空"的工程版。

## 待办 / 可清理项

- `.venv-gpu`（独立 GPU 环境，taichi 1.7.4）与主环境分离：删除它会让 GPU 侧的复现需要重建环境（**仅建议**，不建议清）。
- `results/`、各 `M*_VALIDATION.md` 全文、`alife/gpu/` 的 151 个 alife 文件（1.4 MB）未抢救 ⇒ 若要收缩项目先补这些（本卡 `deletion_readiness: keep` 正因如此）。2026-12-18 已补 10 个关键文档快照到 `code/ext-emergence/docs_202611/`（README、RULES、M3_FINAL、M4A/B、M5、M6 gate/audit/errata/reaction_word），共 171,412 B；仍不能据此删原目录。

> **删除就绪度口径**：本卡的 `deletion_readiness` 只描述**这张卡**；`D:\智能涌现` 能否删除以本卡为准（本项目唯一 project 卡），当前 `keep`。

## ★ 原理（它为什么这么做 / 机制是什么）

**不设计智能，而是设计一个能让"活着"自己出现、自己维持、自己演化的实验场**：只有五条原始局部规则，细胞/团簇/生态都是**观察结果而非程序对象**；并且用"CPU 黄金参考 + GPU 必须复现其科学结论"把参考实现钉死（`transfer_tau=0` 默认关，冻结前后逐位一致）。

## ★ 参考了什么

- **自带规约**：`D:/智能涌现/README.md:8` 逐字引用 **《培养皿》总执行规约 v1.0**（该规约文件本身**未在本仓扫描范围内出现**，属未记录）。
- **冻结锚**：`tag stage1-frozen` = commit `91f368a`；`tag stage1-cpu-frozen` = `d14f08b`（`FREEZE.md:4-5`）。
- **硬件/后端事实**：AMD RX 6800 XT + Vulkan（`results/gpu_env.md`、`VP_VULKANINFO_*` 快照）；Taichi 1.7.4（清华镜像安装）。
- **论文/上游仓库**：**未记录**（人工生命规则是自设计的；盘上未声明参考了哪篇文献）。
