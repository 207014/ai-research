# 13 代码级设计：训练系统（数据 + 课程 + GPU）v0.1
> **状态（12-12 更正）**：本文写于 2026-12-01～12-04。04–24 号是现行自研架构 LifeModel 的设计，25–40 号是当时的学习算法研究，不是废弃历史；后续修正见 49/50 号与 00 号索引，结论是否仍成立以 49 号为准。

> 2026-11-30。一个系统同时满足：真实语料喂得进、固定课程跑得起、显卡用得上、干净不打补丁、结果与调度分离。
> 已实现的标【已做】，未实现的标【待做】。格式同前：旧→新 / 精确代码。

## 0. 三条硬原则

1. **结果与调度分离**：CPU（torch）是逐位参考；GPU 只是调度换挡。任何 GPU 算子必须有与 CPU 的逐位/容差对齐测试。
2. **不打补丁**：不为某个后端改模型数学。DirectML 缺 `solve_triangular`/`tril` 等算子，逐个改写=补丁，**放弃 DirectML**。GPU 走我们自己的 OpenCL 内核。
3. **谁快用谁**：启动时基准测试 CPU/GPU 一步耗时，选快的；不硬绑设备。

## 1. 数据管线【已做】`life/train/data.py`

- 白名单兼容 v1（`approved_main`）/v2（`approved_main_sources`），`blocked` 按相对路径前缀屏蔽（评测/dev 永不进训练）。
- 见证集按文档 MD5 哈希切出（`is_witness_doc`），与训练互不相交，供逆熵门与 heldout 评测。
- 词表字符级 + 字节回退（`Vocab.build`），与模型一致。
- `make_stream` 把文档拼成连续流（文档间 。 分隔），交给现有 `StreamSource`。

实测：`01_中文语料` 20000 篇上限 → 训练 18041 / 见证 1959，词表 5393。

## 2. 训练入口【已做】`life/train/run_train.py`（五阶段全接好）

- `python -m life.train.run_train --stage 1..5 --root … --steps N --d 128 …`
- 阶段 1 语言塑形（use_teacher=False）；2 检索（开老师）；3 事实/稀疏记忆（开老师，事实落窗口外靠检索）；4 数学可验证（答案在窗口内，exact-match 见证）；5 生活/后果（train_lives + BanditWorld 闭环）。
- 阶段 3–5 造流+评测在 `life/train/stages.py`（后台 agent 做，主会话核过：9 测试+全套 65 过）；数据管线扩 `load_records/record_text`（数学 jsonl 无 text 字段，按来源平衡取样）。训练损失仍是 train.py 加权语言损失，targets 只用于评测。
- 实测：阶段1 120 步损失 8.72→5.99；阶段3/4/5 入口冒烟跑通（4 步小模型，评测出 answer_acc/exact_match/best_rate，未训练故≈0 符合预期；阶段5 损失 6.26→5.08 下降）。
- checkpoint 用 `save_weights`（原子写）。`--device auto` 基准谁快用谁；`--device dml` 会如实报错（算子不支持）。

课程（对模型五条通道，固定不改）：1 语言 → 2 检索 → 3 事实 → 4 数学可验证 → 5 生活/后果。
语料在 `D:\语料\四类预训练语料_最终整理`。**接口待对齐**：① 语料 `00_四阶段课程训练总表.json` 编号是 1中/2英/3代码/4数学，与模型课程 1语言/2检索/3事实/4数学/5生活 不一致——入口按模型课程编号，categories 显式映射（阶段4 默认 04_数学语料）。② 部分数学源只有 parquet（NuminaMath-CoT/OpenThoughts/GPT-4中文数学/Qwen2），中文 FineWeb2-HQ/ChineseWebText2.0-HQ 批准目录空或仅 parquet——**未加 parquet 读取（涉及依赖）**；现阶段4 用可读的 jsonl 源（Superior/OpenO1/R1/Claude/Flash）。③ `data.make_stream` 旧怪癖：忽略传入 rng、B 条流相同（阶段1/2 用，未动以免影响现有行为；阶段3–5 造流都用传入 rng）。

## 3. GPU 执行层

### 3.1 已做：运行时 + 矩阵乘【已做】
- `life/gpu/cl.py`：最小 OpenCL 运行时，签名对齐官方 cl.h；句柄存 int、API 处包 `c_void_p`。
- `life/gpu/kernels.cl`：16×16 分块 `mm_tiled`（边界补零，任意尺寸）+ `transpose`。
- `life/gpu/gemm.py`：`gpu_matmul` = autograd Function，正/反向都在卡上（dA=dC·Bᵀ，dB=Aᵀ·dC）。
- 测试 `tests/test_gpu.py`：前向+反向与 torch 对齐（<1e-3）。实测分块 fp32 ≈2.75 TFLOP/s（CPU≈0.9）。

### 3.2 算子库（逐个 fwd+bwd 内核 + 对齐测试，不碰模型）
【已做】matmul（`gemm.py`，fwd+bwd）、transpose、SiLU/exp/add/mul/sigmoid（fwd+bwd）、RMSNorm（fwd+bwd，dw 按列累加）、softmax（fwd+bwd）、`solve_tri`（前代法 fwd）、cross_entropy（逐行 nll fwd+bwd）。测试 `tests/test_gpu_ops.py`、`test_gpu.py` 全过。
【待做】RoPE、cumsum、F.normalize、embedding gather / 稀疏 scatter（PKM）、topk/gather、注意力（matmul+softmax+matmul 组合）、einsum（MemRead/PKM 的批缩并）。
**注意**：`solve_triangular` 自己写前代法（稳定）；不用幂零乘积 `(I+A)(I+A²)…`——fp32 高次幂溢出（已验证 NaN）。

### 3.3 驻留是规模门控的大改，不是补几个内核（算清楚的结论）
读 `model.py`/`attn.py`/`memory.py` 后确认：模型一步**不是**一串大矩阵乘，而是
- Python 控制流：`_scan` 逐 token 循环、`_units`/`_store`/`_roll_up`/`_close` 改 Python 库对象、`_retrieve` 逐流逐轮、`_plan` 用 `pad_sequence`/`searchsorted`/`bincount`；
- 一座会生长的 CPU 侧库 `TorchLibrary`；
- RoPE 用 **float64** 算角度（一生位置很大），本卡 fp32 内核要单独处理；
- 检索 topk/gather/gumbel、PKM 稀疏 embedding 反向。

所以"整步驻留显存"= 把整个模型+库+切句/检索控制流重写成卡上形式，是第二套实现，**S0 上步是控制流瓶颈不是 FLOP 瓶颈**（实测单 GEMM CPU 已快 1.8–2.8×，矩阵只有 128–256 见方）。现在硬做=钻牛角尖+有做出学不了东西的模型的风险。
**结论**：S0 训练用 CPU（谁快用谁，原则 3）；GPU 算子库继续按 3.2 补齐验好，等放大到 S1+（d≥512、大 FFN、大 batch，稠密核 FLOP 占主导）再把稠密核搬上卡。`--device auto` 已实现自动基准选设备。

## 4. 已做 / 待做 清单

## 6. S0 五门课 + 第一次真睡眠（2026-12-01 完成）【已做】

> **2026-12-01 05:30 更正，本节结论作废，原文保留在下面作历史记录。**
> 写这节时我以为“五门课全部跑通”。当天用同一把尺子（`life/tools/ruler.py`）把每个 checkpoint 都量了一遍，事实是：
> **每上完一门只有那一门是好的，前面全被冲掉**（中文损失 3.82→5.01→14.30→27.10，s5 比随机 8.59 还差三倍，
> 给它文章续出来的是生活游戏的记号）。下表的五个数是五个不同 checkpoint 各自最好的一项，不是同一个模型的能力。
> “第一次真睡眠放行”也是在 s5 上做的、学习率试了三次挑的，量到的是“被往读文章拉回一点”，不是学到新东西。
> 完整事实见 `D:\研究\14-交接文档-20261201.md` §5、§1。训练结构的结论也变了：训练期只做语言一门，
> 事实/算术/生活不当课（负责人 12-01 04:55 定的）。本节下面保留的原文读的时候要带着这个更正。

入口：`python -m life.train.run_train --stage N --init checkpoints/<上一阶段>`（词表随 checkpoint 一生不变：`--init` 加载 vocab.json 绝不重建；`--out` 权重+词表同存）。
每门课 3000 步、S0 d=256（12.7M）、CPU、T=256、B=4，全程见证集验收（见证=训练互不相交，永不训练）：

| 课 | 验收指标 | 起点 | 终点 | checkpoint |
|---|---|---|---|---|
| 1 语言 | 中文见证损失 | 8.59（随机 lnV） | **4.01** | s1_d256 |
| 2 检索（开词面老师，余弦退火） | 中文见证损失 | 4.01 | **3.82** | s2_d256 |
| 3 事实远召回（事实在 512 token 外必须翻库；3:1 掺中文复习） | 答案准确率 | 0.21 | **0.45** | s3b_d256 |
| 4 数学（带步骤算术：每 ？ 后的数全可验证；3:1 掺复习） | exact-match（1004 道新题） | 0.03 | **0.70** | s4b_d256 |
| 5 生活/后果（bandit：饿→选动作→后果，评测无老师） | 后半生选对臂 | 0 | **1.00**（前半生 0.88） | s5_d256 |

- 阶段3起每门新课按 3:1 掺旧课复习（`mix_makes`，train.py）：单科连上会把旧课冲掉一大块（实测 s4：中文 3.82→7.24、召回 0.45→0.20）。混科是训练期喂法；**防遗忘的主设计仍是睡眠巩固+逆熵门**，课程混只保白天不塌得离谱。
- 阶段4 语料难题版（`stage4_corpus`）S0 教不会已弃用为非默认：答案 token 只占流 3.6%、无推理过程、题一次性。**带步骤算术**（`stage4(voc)`）每步都是监督信号，exact-match 0.03→0.70。
- 第一次真睡眠（`Sleeper.consolidate`，s5 过一天真实文章后睡一觉）：新见证损失 **−12.49**、参与率 2.09→1.83 不塌、下层/建卡头逐位未动 → **逆熵门第一次在真模型上放行**。学习范围=上层 121 个张量+值表被读的 200 行；通过后 bg 前进、原子存盘。
- 睡眠门两次正确拒绝的经验：喂坏材料（见 §7-3 双层包装）被拦、学习率超参过大（默认 lr=2.0 是未训小模型测试用的；已训模型上参与率塌 3.15→1.0 被拦）——门在按设计工作。

## 7. 本轮修的 bug 与经验（都查实过，下次别再犯）

1. **词表是模型一生状态**：续训必须加载 checkpoint 的 vocab.json，不能按语料重建（阶段3曾因重建出 3625≠5393 直接炸在严格加载）。已定：`save_vocab/load_vocab`，`--init/--out` 成对。
2. **收组 end_pos 乱序会炸库**（model.py `_close`）：上层条目 end_pos 必须 ≥ 库里最后一条——它是"现在收的、晚于一切已存内容才可被检索"的语义本身。修法：`max(组内最大, 库最后一条)`。顺带修 Rust 库 `_View` 负索引（`[-1]` 曾直接传给 Rust 炸 IndexError）。
3. **喂 Life 的日子不能带流格式 token**：`make_stream` 的输出含 `<外><止>` 等格式 token，再包进 `tick([("<外>", …)])` 就是双层包装，上下文全乱（见证损失 16–35 的来源）。正确做法：`tick` 收**纯文本**，格式由 Life 自己搭。同理一拍只喂一个 token 也不行（库里全是单词碎句）。
4. **睡眠学习率是超参不是常量**：默认 2.0 只适合未训小模型的机制测试；已训模型（s5）上用 0.3、steps=6 参与率才不塌。换模型规模要重标。
5. **入口课程分支每个变量都要显式赋值**：拆分 if/elif 时 `use_teacher` 漏赋值直接 UnboundLocalError；`stage4()` 返回 (make, evaluate) 一对，接错不报错但评测全假——评测接线要用冒烟打印核。
6. **训练进程在会话重启后可能没死**（Windows）：监控断了 ≠ 进程死了；重启补跑前先 `Get-CimInstance Win32_Process` 查活进程，别重复起跑。
7. **监控 grep 匹配不了 GBK 中文日志行**：匹配词只用 ASCII（"step|Traceback|Error"）；"等存盘"用 `until` 循环判进程退出，别 grep 中文。
8. **变慢的量化结论**：1 万 token 内每步耗时与库大小无关（1.03–1.41s 平稳）；真训练 115 万 token 时每步 1.25→2.13s 逐段变慢、最后趋稳——嫌疑在超长库的候选打分（对全库点积）与内存页，未定案，S1 上要用更省的检索（子索引/剪枝）再量。

## 5. 没定 / 要量

- GPU 整步是否真比 CPU 快：S0 已基准，CPU 快 1.8–2.8×（控制流瓶颈）；S1+ 再量。
- 阶段4 数学见证：已做答案级 exact-match（_eval_exact，跨窗口接续结算），供逆熵门用。
- 大跑的 checkpoint/恢复与睡眠学习的衔接：待设计。
- 阶段5 闭环 best_rate 要在训练后才有意义（未训练模型很少输出 <动>，n_actions 可能为 0）；学习本身由现有 slow 测试覆盖。
