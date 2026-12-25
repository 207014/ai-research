# 连续自研智能种子

## 唯一目标

造一个自研、连续存在、会随经历改变想法、能稳定终身学习的智能主体。它不是固定回答器：同一身份持续经历时间，理解文字、画面、对话和行动后果，能用新证据纠错，保留旧能力并组合出新能力。

细胞、分裂、进化、能量、稀疏、GPU、Transformer 都只是手段。任何手段只有证明能让主体学得更好、更省、更稳，才保留；否则归档或替换。

## 唯一核心循环

`持续状态与时间 → 感知/回忆 → 预测 → 行动或表达 → 真实反馈 → 更新理解与行为 → 保留 → 再次验证`

没有外部输入时，主体仍维护状态、整理经验、等待或探索。对话、识字、看图、操控身体都是同一循环的不同输入输出，不另造彼此独立的智能模块。

## 当前实现与下一研究核心

当前实现入口：`D:\试验\seed`，默认二进制 `slc`，实现契约见 `D:\试验\FINAL_ARCHITECTURE.md`。  
下一研究核心：`D:\试验\CAUSAL_CORE.md`（CPC-1），目标是泛化、因果干预、程序抽象与跨任务理解；尚未实现。

SLC/LIFE v5 当前只有一个对象：

- 16 字节快速上下文 + 64 维连续递归状态；
- 可学习字节嵌入；
- 两层小型非线性网络；
- 256 类 softmax 下一事件预测；
- 约 99,236 参数（含动作条件后果头）；
- 内容下一字节与动作条件身体位置后果的联合 NLL；
- 全局梯度更新；
- 精确保存全部经历；
- LIFE 有有效片段时按 25% 回放，warmup/无有效片段时 100% LIFE；
- 可塑性维护与 MDL 生长门尚未实现；
- 五流独立序号索引与回放游标、checkpoint提交清单/崩溃尾部恢复；
- 精确16字节context字面索引与决策前top-k唤醒；
- 完整24字节exact记录重复记账（不删历史、不改学习权重）；
- 原子 checkpoint、逐位续训、静默 `idle` 状态推进。

不使用固定手工交互特征、RLS、外部预训练模型、prompt 记忆或任务专用分支。

## 已封存主路径

CRP v1 与 v1.1 已归档到：

`D:\试验\_archive\crp-v1.1`

封存原因：全量 bigram test 4.0937 时 CRP v1.1 为 4.3357；算术从 9/19 退到 0/19。它们保留为基线与负证据，不再作为主训练入口，不再局部调参续命。

其他已证伪路径：HOPE 风格快记忆、可变阶回退、纯局部 Hebbian、prompt 塞记忆、纯生存细胞模拟。失败源码与 checkpoint 仍保留在 `_archive`。

## 正式训练

```bash
cd D:\试验\seed
cargo test --release
cargo run --release --bin slc -- train --events 17653048 --state logs/slc-v2.json --seed 13
cargo run --release --bin slc -- eval --state logs/slc-v2.json --split valid
cargo run --release --bin slc -- eval --state logs/slc-v2.json --split test --test-sha256 e102f5c0a3b7e474212a45b2fdb1e51ce7e5606b20d2e6d05b9ff5358187b461
```

续训：

```bash
cargo run --release --bin slc -- train --resume --events N --state logs/slc-v2.json
```

算术：

```bash
cargo run --release --bin slc -- train-arithmetic --events 2000000 --state logs/slc-v2-arith.json --seed 13
cargo run --release --bin slc -- eval-arithmetic --state logs/slc-v2-arith.json --seed 13
```

LIFE 单流：

```bash
cargo run --release --bin slc -- life --init-from logs/slc-v2.json --state logs/slc-life-world-v1.json --ticks 65536 --seed 13
cargo run --release --bin slc -- life --resume --state logs/slc-life-world-v1.json --ticks N --seed 13
cargo run --release --bin slc -- life-eval --state logs/slc-life-world-v1.json --ticks 32768 --seed 101
cargo run --release --bin slc -- life-eval --state logs/slc-life-world-v1.json --ticks 32768 --seed 101 --control-from logs/slc-v2.json
cargo run --release --bin slc -- life-eval --state logs/slc-life-world-v1.json --ticks 32768 --seed 101 --random
```

## SLC-2 首轮正式结果（2026-11-27）

- 全量文本预训练：17,653,048 事件，86,528 参数，68,958 步，训练 CE 2.0129 bits/byte。
- 预训练多流并行：批量 256、32 条独立短序列并行；262,144 事件约 2.8 秒，全量约 3 分钟。
- valid CE **3.2554**，同前缀 bigram 4.1825。
- test CE **3.1626**，同前缀 bigram 4.0937，优势 **0.9312 bits/byte**；P1 通过。
- 在文本主体上学习算术 2,000,000 事件（25% 回放）后，文本 test CE **3.0212**，不仅未退步还略改善；P3 通过。
- 算术本身仍为 **0/19**，训练 loss 很低但留出不泛化，按预定规则不调参续命。
- 无回放对照造成文本灾难遗忘（test 7.7981），已归档；回放是保持的必要条件。
- SLC-1 文本 test 2.9974 仍优于 SLC-2 的 3.1626；SLC-2 的增益是连续状态与可续状态，不是文本分数更高。
- P2（顺序单遍 vs 打乱多遍）、P4（长期可塑性）、动作/本体感觉、内容寻址记忆、自输出回流尚未执行，不宣称通过。

证据：

- `seed/logs/slc-v2-train.log`
- `seed/logs/slc-v2-valid.json`
- `seed/logs/slc-v2-test.json`
- `seed/logs/slc-v2-continual2-test.json`
- `_archive/slc-v2-no-replay-forgetting/`

## LIFE v4 对齐前历史真实世界结果（2026-11-27，仅留痕）

- 接入真实身体/物体 World：29 维语义量化观测、WAIT/MOVE、动作条件身体位置后果头。
- 99,236 参数；65,536 tick 单流训练，7,281 次更新。该读数来自270事件近似窗，不作为当前256事件合同的能力证据。
- 未见 world seed：trained outcome NLL **1.0673**、目标到达 **0.6541**；random-legal **1.3600 / 0.2484**；frozen-pretrain **2.0000 / 0.2495**。
- 合法盲选目标到达约 **0.2501**。
- 窗口中途 SAVE/LOAD 与不中断续训指纹完全一致。
- `idle` 为强制 WAIT 受控测量，只推进世界与经历账，不进入梯度窗，不算学会等待。
- 仍未实现：语义/状态相似内容寻址推理（字面context索引已实现）、scheduled sampling、结构生长、长期可塑性、v4 LIFE自动迁移、语言/算术/视觉/对话。

证据：`seed/logs/slc-life-world-v1.json`、`seed/logs/slc-life-world-v1-smoke.json`；契约见 `FINAL_ARCHITECTURE.md` §10。

## LIFE v5 当前逐流游标与恢复 smoke（2026-11-28）

- 1,000 tick：30,000精确事件、117次更新、116次World回放、1次warmup LIFE-only；World窗口起点计数29,952，游标9,860，回放clone不增加exact事件；字面context索引7,264个唯一键，最终边界top-k探针命中0。
- 完整24字节exact记录唯一键13,684、重复记录16,316（N−U）；与pre-dedup基线exact SHA、fingerprint、checkpoint SHA和训练指标完全一致。
- 直接运行与7+993续训fingerprint一致：`482a3347e9894b73ac80cfbe0cf9af931c1ab7a484c4d928f2785886738c0d7b`；checkpoint SHA256一致：`e9095a820ec235f4e9bc24f65a121c8f46514db119eda1c8ccf3d5a4f8242023`。
- `cargo test --release --bin slc` 21/21通过；覆盖逐流游标、回绕、未来泄漏、索引/语义/快照篡改、未提交尾部恢复、预训练长度溢出、v4/Replay-load拒绝、字面context唤醒和24字节重复记账。
- checkpoint是唯一提交清单：exact/replay/五索引SHA＋fsync，pending rename后fsync父目录；加载截断未提交尾部。
- 旧111次更新日志由未重建主二进制产生，已作废；旧7,281次更新属于270事件近似窗，仅留痕。
- 本 smoke 只证逐流记账与崩溃恢复，不证明内容寻址检索、旧任务保持、持续学习或 通用智能。

证据：`D:\研究2\evidence\slc_evidence_dedup_direct_final.log`、`slc_evidence_dedup_split_resume_final.log`、`slc_evidence_dedup_tests_final.log`；content-wake与v4/v5对齐前证据保留为历史。

## 验收口径

预注册门：

1. 文本 test CE 至少比同经历前缀 bigram 低 0.50 bits/byte。
2. 顺序单遍训练与打乱多遍差不超过 0.20 bits/byte。
3. 学新领域后旧领域退步不超过 0.30 bits/byte。
4. 多轮切换后末轮学习损失不比首轮差 0.20 以上。
5. 未过能力门之前禁止结构生长。

测试绿只证明实现不变量，不证明智能。细胞数、参数量、训练时长、loss 下降都不能替代真实留出、跨会话保持和旧能力保留。

## 归档

- 旧版本、失败实验、临时脚本：`D:\试验\_archive`
- CRP v1.1 源码与证据：`D:\试验\_archive\crp-v1.1`
- 唯一现行架构：`D:\试验\FINAL_ARCHITECTURE.md`

当前版本是**可正式训练的核心**；在预注册门全部通过前，不宣称 通用智能、对话、视觉或超越前沿模型。
