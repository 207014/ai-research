# SLC / LIFE：连续状态与动作后果主核心

唯一入口：`D:\试验\seed`。默认二进制：`slc`。架构契约：`D:\试验\FINAL_ARCHITECTURE.md`。

## 核心

- 16 字节快速上下文 + 64 维连续递归状态；静默时状态继续演化。
- 可学习字节嵌入。
- 两层小型非线性网络。
- 256 类 softmax 下一事件预测。
- 约 99,236 参数（含 9 动作 × 4 身体位置后果头）。
- 序列 BPTT，全局梯度更新。
- 精确保存全部经历、5% 分层回放。
- 真实 World 的 WAIT/MOVE 动作—后果闭环。
- 可塑性维护、MDL 生长门。
- 原子 checkpoint、逐位续训、`idle` 静默推进。

没有固定手工特征、RLS、外部模型、prompt 记忆或任务专用分支。`lifelong-cell` 仅保留数据、算术流、封印测试与 unigram/bigram 基线。

## 训练

```bash
cargo test --release
cargo run --release --bin slc -- train --events 17653048 --state logs/slc-v1.json --seed 13
cargo run --release --bin slc -- eval --state logs/slc-v1.json --split valid
cargo run --release --bin slc -- eval --state logs/slc-v1.json --split test --test-sha256 e102f5c0a3b7e474212a45b2fdb1e51ce7e5606b20d2e6d05b9ff5358187b461
```

续训：

```bash
cargo run --release --bin slc -- train --resume --events N --state logs/slc-v1.json
```

算术：

```bash
cargo run --release --bin slc -- train-arithmetic --events 2000000 --state logs/slc-v1-arith.json --seed 13
cargo run --release --bin slc -- eval-arithmetic --state logs/slc-v1-arith.json --seed 13
```

## 首轮正式结果

- 17,653,048 事件，86,528 参数，68,958 步，训练 CE 2.0129。
- 并行预训练：批量 256、32 条短序列；262,144 事件约 2.8 秒，全量约 3 分钟。
- valid CE 3.2554，同前缀 bigram 4.1825。
- test CE 3.1626，同前缀 bigram 4.0937；优势 0.9312，P1 通过。
- 学算术后带 25% 回放，文本 test 3.0212，P3 通过。
- 算术留出仍 0/19；无回放对照灾难遗忘到 7.7981，已归档。
- SLC-1 文本 2.9974 仍更好；SLC-2 的增益是连续状态，不是文本分数。
- P2/P4、动作/本体感觉、内容寻址记忆、自输出回流尚未执行。

证据：`logs/slc-v2-train.log`、`logs/slc-v2-valid.json`、`logs/slc-v2-test.json`、`logs/slc-v2-continual2-test.json`。

## LIFE v4 真实世界 smoke

- 29 维观测按语义量化为字节流；9 个动作直接条件化 4 类身体位置后果。
- 65,536 tick 单流训练；未见 world seed：trained NLL 1.0673 / 目标 0.6541，random 1.3600 / 0.2484，frozen 2.0000 / 0.2495。
- 窗口中途续训指纹一致；`idle` 强制 WAIT 只记录、不训练。
- 内容记忆、scheduled sampling、生长、可塑性、语言/算术/视觉仍未实现。

## 预注册门

- 文本 test CE 比同经历前缀 bigram 低至少 0.50 bits/byte。
- 顺序单遍与打乱多遍差不超过 0.20 bits/byte。
- 学新领域后旧领域退步不超过 0.30 bits/byte。
- 多轮切换后末轮学习损失不比首轮差 0.20 以上。
- 未过能力门之前禁止结构生长。

未过门即归档，不调参续命。

## 构建边界

默认构建与测试只包含 `slc` 和基础库。`fastmem`、`arithmetic_mlp` 保留为显式 experimental 二进制；旧集成测试不进入默认回归。CRP v1.1 源码与证据在 `D:\试验\_archive\crp-v1.1`，不再编译为主路径。

## 边界

测试绿、loss 下降、参数量都不等于智能。当前只证明一个可维护、可续训、可能产生真实留出收益的连续核心。未过预注册门前，不宣称 通用智能、对话、视觉或超越前沿模型。
