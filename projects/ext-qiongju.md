---
id: proj-ext-qiongju
title: "穷举·五 AI 最小通用智能体 验收（D:/穷举）：九条口径、16 条实测教训、ai-1 最接近"
type: project
status: archived
created: 2026-12-24
updated: 2026-12-24
summary: "2026-12-18 五个子代理各造一个最小通用智能体（ai-1 一条创新流/ai-2 时间核记忆场/ai-3 时钟场/ai-4 无产出/ai-5 余流），九条验收全不过。ai-1 唯一脱离字频（中文留出 3.326<4.038）但过拟合+学代码伤中文；16 条实测教训（13 种步长律被否、DML autograd 偏 22.3%、辅助项盖主预测）。"
tags: [穷举, 最小通用智能体, 验收, 步长律, 负结果, 字节级, elman, 实测教训, 2026-12-18]
source_paths:
  - D:/穷举
  - D:/穷举/验收.md
  - D:/穷举/ai-1
  - D:/穷举/ai-2/理论.md
  - D:/穷举/ai-3
  - D:/穷举/ai-5
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 13
  notes: "2026-12-24 复核会话整读：验收.md 全文（23,212 B）、ai-1 理论/报告全文、ai-2 理论全文、ai-3 理论/报告全文、ai-5 理论/报告全文、ai-1 train.log 全部评估行（含 12-19/20 续跑尾部）、train_旧方向.log 头部、ai-3 train_梯度对拍.log 全文、ai-5 两份保留日志尾部、续跑核对.log。ai.py/clockfield.py/yuliu.py 源码未逐行读（形态判定引 lead 在验收.md 的读码结论）；ai-3 train_第三跑.log（1.8 MB）只按验收.md 摘录未逐行；ai-5 body.pt（587 MB）未打开。"
deletion_readiness: partial
what_would_be_lost: "已抢救 27 文件 / 19,788,664 B（全部理论/报告/源码/小日志/三个 ai-1 快照 + ai-3 出生快照，SHA256 见 code/proj-ext-qiongju/_SALVAGE_MANIFEST.json）。若删原目录仍会失去：(1) ai-5/body.pt 586,997,393 B（262 次更新后的 8.2M 参数主体终态）与 body_出生.pt 32,952,428 B——未入库；步长律第五版若要续证只能从它续；(2) ai-3/train_第三跑.log 1,800,475 B 原始逐行日志（验收.md 已摘录关键读数，但完整轨迹只在此）；(3) __pycache__ 两份 .pyc（可由源码再生）。ai-2 只有理论（三个子代理上下文耗尽未实现）；ai-4 无任何产出。"
salvaged_code:
  - path: code/proj-ext-qiongju/验收.md
    source_path: D:/穷举/验收.md
    source_sha256: 1e8660d1aad481abd26be0b1b2843d87c259b328047151d2ab623c90576f4778
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/报告.md
    source_path: D:/穷举/ai-1/报告.md
    source_sha256: 019d8fd676a9178c0d7f7498d465c4aac7c87ae8c08b53a27fbada2635bee316
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/ai.py
    source_path: D:/穷举/ai-1/ai.py
    source_sha256: 3234ab8ee20f05470d55ac11d66a0557ceac8e1b11e2c7395813f8d2dcc88ce7
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/ai_旧方向.py
    source_path: D:/穷举/ai-1/ai_旧方向.py
    source_sha256: 006c9589d144070d6b444fa09e0034cb8e951c0bf3193492288568af57229d79
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/train.log
    source_path: D:/穷举/ai-1/train.log
    source_sha256: 16148c2503b2b45f01c42a6c6eb8cf7575da880923779bb7a9b4324acdb61639
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/train_旧方向.log
    source_path: D:/穷举/ai-1/train_旧方向.log
    source_sha256: a0c4ebb7b76fe3d0c265de9696d1f23be511cb63b76a563b73cac9eed9921683
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/train_新方向.log
    source_path: D:/穷举/ai-1/train_新方向.log
    source_sha256: 6943c7a168a4477cdeea72ccbbbd3c02fa041fbe3e85a1ca7230b2c299566b50
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/续跑核对.log
    source_path: D:/穷举/ai-1/续跑核对.log
    source_sha256: 6040682d8c447ca68bda112ae9ff4b16a0dbabdbeea5da2ab4cc52ffc0cec1c1
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/逐位置平方和核对.log
    source_path: D:/穷举/ai-1/逐位置平方和核对.log
    source_sha256: 880b1f37d2eb82cb38c939bd10e37eceab6585942225ca39e1b34da718ec3dbe
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/birth.json
    source_path: D:/穷举/ai-1/birth.json
    source_sha256: 27172fc95eacb097afac94cd5d25be7d860b01a83cadc2b0c119323b4a25f6ac
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/birth_新方向.json
    source_path: D:/穷举/ai-1/birth_新方向.json
    source_sha256: 27172fc95eacb097afac94cd5d25be7d860b01a83cadc2b0c119323b4a25f6ac
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/latest.pt
    source_path: D:/穷举/ai-1/latest.pt
    source_sha256: 08649e79e04d29b441ba78f37bc4f3ae3917ef251b5a7c2ed2fbdd48ae48e354
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/latest_新方向.pt
    source_path: D:/穷举/ai-1/latest_新方向.pt
    source_sha256: 1a88bc11f9c584a865875e423b1136fb8de0a760300bb42c48fc579aa240ef2a
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-1/latest_旧方向.pt
    source_path: D:/穷举/ai-1/latest_旧方向.pt
    source_sha256: 8cc9ce724d7cb09d4894bc704f3bb617536fc0e0bdeabe9f02d3489adee073f5
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-2/理论.md
    source_path: D:/穷举/ai-2/理论.md
    source_sha256: 2c65772317ecd551a775df6cbdcacacb397167c6668bdc32dcb21e5d478d432c
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-3/理论.md
    source_path: D:/穷举/ai-3/理论.md
    source_sha256: 89e9009b834501b731604eaeaee52a61fff7fc4f5092d1857c8d697b7721eaea
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-3/报告.md
    source_path: D:/穷举/ai-3/报告.md
    source_sha256: 0e1fc29e63a6265286d3837f4baa99b19a52f77c9bc91d3c1919f0fce670fc7e
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-3/clockfield.py
    source_path: D:/穷举/ai-3/clockfield.py
    source_sha256: 99c209cd84d6a6146ad047245db3f98b685927e229628d3616c121ce639c0a5f
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-3/train_正式.log
    source_path: D:/穷举/ai-3/train_正式.log
    source_sha256: f7c4ecab274d6da51452b3c5f0ffe6df336383957fea6aa5f1860e8face706b3
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-3/train_梯度对拍.log
    source_path: D:/穷举/ai-3/train_梯度对拍.log
    source_sha256: b6c7f3f47756728d65524f7713a6ef50e3ddb73da3b5eb152ea4ae8f6e379577
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-3/出生.pt
    source_path: D:/穷举/ai-3/出生.pt
    source_sha256: 8a667c9c87ae4a4d8bca55c23379b908fd18dd2762e8aeb68335db9b239ac7ce
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-5/理论.md
    source_path: D:/穷举/ai-5/理论.md
    source_sha256: aaf70ac4644f80c7afe84cbb0a0f2d17e1f6f189f47a481a689b08bd90a92e97
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-5/报告.md
    source_path: D:/穷举/ai-5/报告.md
    source_sha256: 2172644f7d5e8068a8313feecd47e3b8c49527f258ab8f37ee455c3bfaeaa6c0
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-5/yuliu.py
    source_path: D:/穷举/ai-5/yuliu.py
    source_sha256: be2b3c51d0ee30d0d381529a413ff7fd972400386eb999ad018d2e057f57d6c8
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-5/训练_19h38_第四版步长律_已停.log
    source_path: D:/穷举/ai-5/训练_19h38_第四版步长律_已停.log
    source_sha256: 44ac84cbad2ba637f4917305a6c0ddcab625ffa69a3eb9d0c788bca25d1a1fca
    copied_at: 2026-12-24
  - path: code/proj-ext-qiongju/ai-5/训练_19h55_字损失量迁移_被停.log
    source_path: D:/穷举/ai-5/训练_19h55_字损失量迁移_被停.log
    source_sha256: c8b7dd6cde7367151c2d5806b40cb6f973e5a961b70d3a92410d60ec36d3d75d
    copied_at: 2026-12-24
references:
  - "无外部论文/上游代码（五份理论均自研）。内部引证：D:/生命循环/推导.md §三十二（A32 留出 499 篇单字 CE 6.052、上下文增益 0.095–0.137 nat）、§三十（A29 单场方程）；D:/生命循环/TASK_STATE.md A17（Eout 梯度占全局 1.25%、归一化步长 6e-8/元素）、A32、A36（同世界 val 6.43→6.98）。"
  - "验收九条的出处是负责人的唯一最终目标（同一主体从极小种子在真实经历中形成知识/记忆/结构/算法，持续变强、经历改变后果、同等能力更省算力）与 12-12/12-13 在案口径；省算力的边际收益口径为负责人原话「用最少的东西完成预测就是最好的；不能为缩导致不准、不能为准无脑扩」（验收.md §一）。"
reproduce: |
  1) 读 code/proj-ext-qiongju/验收.md（总账，九条口径+总表+16 条实测教训）→ 各 ai-N/理论.md（方程全文）→ 各 ai-N/报告.md（读数与判定）。
  2) 复算 ai-1：环境需 torch（原用 C:\权重研究\gpu_env，现迁 D:\权重研究\gpu_env，venv 断链修法见 exp-ext-gpu-env-broken-interpreter）。训练为 CPU 8 线程，B=128 条流×T=256 拍，参数 113,157，出生只开 16 通道，种子 1（birth.json 记录）。判据：中文留出（每 16 篇留 1）CE 对字节频率 4.038、均匀 5.549 并排；续跑一致性用 续跑核对.log 的口径（不中断 12 步 vs 第 6 步存档新进程续跑，逐位相同）。
  3) 复算 ai-3：`python clockfield.py --tag 正式 --budget 秒数`（d=256、d₀=64、K=3，参数 1,775,360；DML 需注意 e 的 autograd 梯度偏 22.3%，代码已手写 δe）。判据：留出 CE 对字节频率 4.036/相邻字节 3.354；时间流 R² 相对均值预测。
  4) 复算 ai-5：`python yuliu.py --minutes 150 --log 训练.log --body body`（B=768、T=32、d=256、词表 15414 来自 D:/生命循环/vocab_stage1_fixed.json，参数 8,237,114）。判据：留出（64 条×16,448 字）对字频 5.937；步长律第五版（迁移用字损失量）是唯一未被否定的版本但只跑了 27 次更新。
  5) ai-2 无实现，只能按理论.md 的 E1–E8 重写（按通道时间核并行展开+多簇矩阵状态，三个子代理都因此耗尽上下文——单人一次做不完，需拆子任务）。
relations:
  - type: depends_on
    target: proj-ext-corpus
    evidence: "验收.md §三 ai-1 三段训练用中文/代码真实语料（每 16 篇留 1）；ai-5 理论.md §六语料清单与 ai-2 理论.md §6 都指向四类预训练语料与 zh_clean（D:/语料）；ai-5 词表 15414 来自 D:/生命循环/vocab_stage1_fixed.json。"
  - type: depends_on
    target: proj-ext-weight-research
    evidence: "ai-5 理论.md §八运行命令用 C:\\权重研究\\gpu_env\\Scripts\\python.exe（torch 2.4.1+DML）；ai-1/ai-3 的 DML 训练与梯度对拍同环境。该 venv 现迁至 D:\\权重研究\\gpu_env 且解释器断链（见 exp-ext-gpu-env-broken-interpreter）。"
---

# 穷举 · 五 AI 最小通用智能体 验收（D:\穷举）

> 快照锚：2026-12-18 17:25 派 5 个子代理，21:20 验收定稿（验收.md 最后更新）。本卡 2026-12-24 复核实读建卡；ai-1 在 12-19/20 有两段未写报告的续跑（见「到哪一步」）。**全部读数分「实测（日志在盘）」与「报告自述（原件已被覆盖/删除）」两类，不混用。**

## 是什么

负责人 2026-12-18 下达的穷举实验：一个子代理独立自研一个 AI，做「最小通用智能体」；lead 只验收不干活。产物五个目录 ai-1…ai-5（ai-4 无产出目录）。各份理论作为负结果与备选方案存档；ai-1 的理论原文未随本仓发布，其实现与训练读数完整保留在 ai-1/ 目录。

## ★ 原理（九条验收口径 + 各家方程一句话）

**九条必须同时成立**（验收.md §一；形态类 1–3 读源码判，实测类 4–9 看日志）：

1. 一体：一套方程、单一入口、干净新源码；无模块拼装/开关/特例/预训练权重/手写知识/模拟。
2. 芯片原生、高维：只有矩阵乘、逐元素、gather-scatter；无查表器、无卡阈值。
3. 无固定常数：步长、衰减、宽度都是模型自身状态的连续函数。
4. 极小种子、同一主体：状态连续流动不倒带；保存后能原样续跑。
5. 真实经历中持续变强：留出损失随经历持续下降且**明显低于同一留出流上的字频损失**；学新后总能力不降。（核心判据=脱离字频；上一轮生命循环上下文增益只有 0.095–0.137 nat，从未脱离。）
6. 时间理解随经历上升。
7. 经历改变后果：有前后对照数。
8. 同等能力更省算力：负责人边际收益口径「多想一拍更准就继续，没有收益就收，没有阈值；每个问题有自己的迹；看实际执行的算力」。
9. 全参数可写，压力下容量能长。

**五家方程核心**（全文在各理论.md；ai-1 理论原文未随本仓发布，其余已逐字入库）：

| AI | 核心一句话 | 状态方程 |
|---|---|---|
| ai-1 一条创新流 | 状态每拍非线性反馈进提议与增益；输出回环 ξ=p̂·C 进输入；边际收益迹决定思考层走不走 | `ŝ=E⊙s; [c;g]=[tanh;σ](W[ŝ;x;ψ;ξ]+b); s←s+g⊙(c−s)`；学习律旧方向 `Δθ=−α·G/√(ΣG²)`、新方向对角牛顿 `Δθ=−α·G/F`（F=模型分布抽样的逐位置梯度平方和），ρ=真实下降/一阶预测下降控制 α |
| ai-2 时间核记忆场 | 意外决定算力与写入强度；记忆是高维关联场按通道时间核淡去、幅值竞争读出；步长由割线曲率+走后再量+退回减半 | `S_h←Diag(λ)S_h+vkᵀ; y=Sᵀq`，λ_j=exp(−(Δ/Δ̄)e^{−ℓ_j})；训练按结合律子块并行展开（未实现） |
| ai-3 时钟场 | 多时钟幅值归一叠加场；回环只喂上一拍没料到的部分；逐块岭回归解+下一窗口量步长 | `h_t=c⊙h_{t−1}+(1−c)⊙u_t` 的 (d,T,T) 并行闭式；`d_P=−(XᵀX+λI)⁻¹Xᵀδ(δᵀδ+λI)⁻¹`，λ=噪声方差/先验方差 |
| ai-4 | 无产出（从派活到停止没有任何文件/回应） | — |
| ai-5 余流 | 只让「没被预测到的部分」流动：ε=e−p̂ 是状态唯一输入；步长由迈步之后的后果拟合二次律定 | `x←a⊙x+(1−a)⊙c`，a=exp(−(Δτ/K)exp(pre_r))；`Δ=S_f·α−q·α²` 加权最小二乘，α=S_f/(2q)≤1/d |

## ★ 怎么实现（文件、参数、命令）

| AI | 入口 | 规模 | 训练配置（实测那几跑） |
|---|---|---|---|
| ai-1 | ai.py（600 行，对角牛顿版）/ ai_旧方向.py（570 行，第一段+第三段用） | 113,157 参数，D=128 出生开 16，KMAX=2 | CPU 8 线程，B=128 流×T=256 拍=32,768 字节/步；种子 1；中文每 16 篇留 1；三段共约 6200 万字节 |
| ai-2 | 无代码，只有理论.md（E1–E8） | — | 三个子代理（ai-2/2b/2d）都在写出可训练代码前耗尽上下文 |
| ai-3 | clockfield.py（675 行） | 1,775,360 参数，d=256 d₀=64，K=3 | DML；`--tag 正式 --budget 秒数`；四跑，第三跑 1920 步（1180 万字节）后发散 |
| ai-5 | yuliu.py（631 行） | 8,237,114 参数，d=256，词表 15414 | DML B=768×T=32；第五版 B=1536×T=16 只跑 27 次更新被停（显存 15.55GB 卡机） |

运行环境统一 `C:\权重研究\gpu_env\Scripts\python.exe`（torch 2.4.1+DML）——该路径现已失效，venv 迁至 `D:\权重研究\gpu_env` 且解释器断链，修法见 exp-ext-gpu-env-broken-interpreter。

ai-1 命令口径（报告.md §1/§3）：训练日志每行一个 JSON（字段 step/tokens/alpha/rho/zh.full.ce/zh.reset.ce/code.full.ce/unigram_zh/unigram_code/time_base_zh…）；「无记忆」对照=每个事件前把状态和预期清零再前向。

## ★ 参考了什么

自研，无外部论文/上游仓库。内部引证链（各理论第一节）：D:\生命循环\推导.md §三十二（字频 6.052/增益 0.095–0.137）、TASK_STATE.md A17（Eout 饿死：梯度占 1.25%、步长 6e-8）、A36（val 6.43→6.98）。九条口径出处是负责人 12-12/12-13 在案硬令与唯一最终目标（见 frontmatter references）。

## ★ 完成了什么（状态 + 可复算读数）

**总结论：五个 AI 没有一个通过九条验收**（验收.md §六）。

| 条目 | ai-1 | ai-2 | ai-3 | ai-5 |
|---|---|---|---|---|
| 1 一体 | 满足 | 理论满足，无代码 | 满足 | 满足 |
| 2 芯片原生 | 部分满足 | 无代码 | 满足 | 满足 |
| 3 无固定常数 | 满足（附设定数清单） | 理论满足 | 部分满足（两处未申报手写数） | 部分满足 |
| 4 续跑 | 满足（12 步逐位相同） | 无读数 | 基本满足（续跑后损失差 1.3% 未归因） | 不满足（未测） |
| 5 持续变强 | **不满足** | 无读数 | 不满足 | 不满足 |
| 6 时间在学 | 不满足 | 无读数 | 不满足 | 不满足 |
| 7 经历改变后果 | 满足 | 无读数 | 形式上满足 | 满足一种对照 |
| 8 省算力 | 不满足 | 无读数 | 证据不足 | 不满足 |
| 9 可写/生长 | 可写满足，生长不满足 | 无读数 | 上限内满足 | 可写满足，生长未触发 |

**ai-1 三段实测**（train_旧方向.log / train_新方向.log / train.log，全部在盘已入库；基线：均匀 5.549、字节频率中文 4.038 / 代码 7.624）：

- 第一段（0–600 步，纯中文 1966 万字节）：中文留出 3.764→3.812→3.551→3.601→3.422→**3.326**（唯一脱离字频）；清空记忆 4.03–4.49；训练损失 3.63→2.77，**train-val 差从 0.13 扩大到 0.55（过拟合）**。
- 第二段（对角牛顿，0–200 步）：留出 4.183/4.040 都高于字频；步长被顶到 14.66/19.86（曲率单样本估计噪声大）；第 100 步后被 lead 叫停。
- 第三段（600–1100 步，中文代码交替）：代码留出 4.899→**3.222**；中文留出 3.326→3.655/3.643/4.076/3.754/**4.086**（**学代码伤中文**）；两留出合计 8.225→6.922（800 步）→7.308。第 900 步 ρ=1.364≥1 时步长被放到上界 1.02，正是该段最差留出 4.076。
- 时间理解：「已过多久」3.80–8.17，基线 1.44，全程更差。思考层：训练态思考后损失始终高于思考前（600 步 2.893/2.950 对 2.771），无收益。
- 12-19/20 续跑（train.log 尾部，无报告）：一段 resume step600 后到 step56 停（alpha 18.19，zh 4.410）；另一段 step1 即停（alpha 2.20，zh 5.551）。这两段是新方向的短冒烟，未产生可用结论。

**ai-3**（第三跑 train_第三跑.log 1.8MB 在盘未入库，读数经验收.md 核对）：留出出生 5.539→最好 4.762（1140 步）→51.6（1920 步，发散）；字频基线 4.036、相邻字节 3.354——从未脱离。时间流 R² 全程为负（−367→−2.73→−4.93）。根因（实测+推导）：14 个时间流项求和占总损失 80–83%，其梯度经共享场回流把字节预测从 4.7 推到 150+。DML 上 e 的 autograd 梯度偏 22.3%（train_梯度对拍.log：max_rel=0.2229），手写 δe 后 6e-7。

**ai-5**（两份日志在盘已入库）：留出（64 条 16,448 字，字频 5.937）9.643/9.741→6.744/6.825（40 次更新）→6.836/6.896（240 次）——未脱离字频且 40 次后不再降。时间 NLL 6.516/6.767 对常数基线 1.634/2.671 更差。多想最多只好 0.004 nat；实际拍数 5→3→4（被逐流噪声推高）。第五版（迁移改字损失）27 次更新步长稳 1.93e-3、字损失 9.643→7.337，未到留出测量点被停，**不能据此下结论**。

**16 条实测教训**全文在验收.md §四（已逐字入库），要点：辅助项求和盖过主预测；步长插值模型在二次区域外偏 1–3 个数量级；DML autograd 静默偏 22.3%；uint8「乘2减1」回绕成 255 使模型变空操作；小矩阵 DML 0.5–1k B/s 比 CPU 8 线程 13–22k B/s 慢一个数量级；**13 种步长/方向写法被实测否定**（ai-5 六种、ai-1 对角牛顿六种、ai-3 两个插值模型）；步长迁移必须用主预测损失量（时间项批间波动 0.377 对真实效果 0.059）；偏置用统一出生步长 1/d 慢 256 倍（扇入=1 应取 1）。

## 到哪一步（事实层，2026-12-24 实测）

- `D:\穷举` 36 文件 / 641,592,063 B（612 MB）。大头：ai-5/body.pt 587 MB、body_出生.pt 33 MB、ai-3/出生.pt 7.5 MB、train_第三跑.log 1.8 MB。
- 无 README、无 git、无 TASK_STATE。验收.md（23,212 B，12-18 21:12）是唯一总账。
- ai-1 的 birth.json/latest.pt mtime 12-20 13:19（12-19/20 有续跑）；其余全部 12-18。ai-4 无目录。
- 12-18 知识库建卡时（03:xx）本验收（21:20）尚未发生，故此前无卡；本卡为 2026-12-24 补建。
- 过程事实（验收.md §五）：19:57 显卡被压满（90.7%、显存 15.55/16GB），lead 停 ai-3/ai-5 显卡训练后只许 CPU；ai-5 重开时删除/覆盖了五次失败日志（引用读数来自删除前打印）；ai-1 曾被 lead 以「留出不再下降」误裁定重跑，后更正（当时只有前四个评估点，后两点 3.422/3.326 仍在降）。

## 怎么重新做出来 / 怎么重新拿回来

见 frontmatter reproduce 1–5。核心口径：**判「学会」只看留出对同流字频基线**；步长律已否定 13 种写法，重试前先读验收.md §四，别重跑；ai-2 理论完整但实现量大（按通道时间核并行展开+多簇状态），要拆子任务做。

## 关键代码（自足性）

完整源码已逐字入库（ai.py 29,165 B / ai_旧方向.py 27,659 B / clockfield.py 32,640 B / yuliu.py 30,115 B）。核心方程内联：

```python
# ai-1 唯一状态方程（事件拍与思考层共用；报告.md §2）
shat = E * s
pre = torch.cat([shat, x, psi, xi], -1) @ W.T + b
c, g = torch.tanh(pre[:, :D]), torch.sigmoid(pre[:, D:])
s = s + ge * (c - s)   # 事件拍 ge=g；思考层 x=0，ge∈{0,1} 由边际收益迹决定
# 输入含回环：x = tanh([bits; ξ]·B + b_x)，ξ = softmax(logits_prev) @ C（257×9 位编码，detach）
# 旧方向学习律：v←v+G²; Δθ=−α·G/√v; α≤S(参数RMS); ρ<1: α←min(α/(2(1−ρ)),S); ρ≥1: α←S; ρ≤0 退回
```

```python
# ai-3 场的并行闭式（理论.md E3）：h_t = c⊙h_{t−1}+(1−c)⊙u_t 的窗口展开
# N_t = c^{t+1}⊙H + Σ_{s<t} c^{t−1−s}⊙u_s；h = N ÷ 同式作用于全 1 的幅值和（(d,T,T) 批量矩阵乘）
# E8 岭回归方向：d_P = −(XᵀX+λI)⁻¹ Xᵀδ (δᵀδ+λI)⁻¹，λ=本块误差均方/参数实测方差
```

```python
# ai-5 意外驱动（理论.md E2/E3）+ 步长二次律（E7 第五版）
eps = e_t - E.T @ softmax(logits_prev)          # 意外是唯一输入
a = exp(-(dt/K) * exp(W_r @ x + U_r @ eps + w_d*log(dt/dt_bar) + b_r))
x = a*x + (1-a)*tanh(W_c @ x + U_c @ eps + v_d*log(dt/dt_bar) + b_c)
# Δ_t = CE_t − CE_{t+1}（下一批的字损失差，不用总损失）；加权最小二乘拟合 Δ=S_f·α−q·α²；α=S_f/(2q)，上界 1/d
```

## 坑与教训

见 exp-ext-qiongju-stepsize-lessons（16 条实测教训的机制归纳）。另有三条过程纪律教训（验收.md §五）：失败日志不许删（ai-5 删了五份，读数只剩转述）；lead 裁定要等全部评估点（ai-1 误裁定）；加批前先量显存（ai-5 B1536 卡机）。

## 待办 / 可清理项

- deletion_readiness: partial——理论/源码/关键日志/小快照已全入库；ai-5 两个大快照（620 MB）与 ai-3 第三跑完整日志（1.8 MB）未入。若后续要续证步长律第五版，先抢救 body.pt。
- 不开 cleanup_candidate：ai-5/body.pt 是第五版步长律唯一终态，且 12-18 台账未把本目录列入保留清单（当时验收未完成），去留需负责人确认。
- 不要复活被否定的 13 种步长律。
