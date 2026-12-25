# 连续自研智能种子

## 唯一目标

造一个自研、连续存在、会随经历改变想法、能稳定终身学习的智能主体。它不是固定回答器：同一身份持续经历时间，理解文字、画面、对话和行动后果，能用新证据纠错，保留旧能力并组合出新能力。

细胞、分裂、进化、能量、稀疏、GPU、Transformer 都只是手段。任何手段只有证明能让主体学得更好、更省、更稳，才保留；否则归档或替换。

## 唯一核心循环

`持续状态与时间 → 感知/回忆 → 预测 → 行动或表达 → 真实反馈 → 更新理解与行为 → 保留 → 再次验证`

没有外部输入时，主体仍维护状态、整理经验、等待或探索。对话、识字、看图、操控身体都是同一循环的不同输入输出，不另造彼此独立的智能模块。

## 当前主核心：SLC-1

唯一实现入口：`D:\试验\seed`，默认二进制 `slc`。唯一架构契约：`D:\试验\FINAL_ARCHITECTURE.md`。

SLC-1 只有一个对象：

- 16 字节快速上下文 + 64 维连续递归状态；
- 可学习字节嵌入；
- 两层小型非线性网络；
- 256 类 softmax 下一事件预测；
- 约 86,528 参数；
- 下一事件交叉熵作为唯一损失；
- 全局梯度更新；
- 精确保存全部经历；
- 5% 分层回放；
- 可塑性维护与 MDL 生长门；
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
