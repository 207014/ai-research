# CPC-1 函数级施工图

日期：2026-11-27  
上游规格：`D:\试验\CAUSAL_CORE.md`  
状态：可执行施工合同；未完成前不得开始正式训练。

## 1. 文件职责

- `seed/src/bin/cpc.rs`：CLI、训练循环、checkpoint、预注册验收入口。
- `seed/src/bin/cpc/model.rs`：动态同构图状态、统一更新 \(U\)、前向/反向、模型式规划。
- `seed/src/bin/cpc/world.rs`：可干预身体/物体世界与观测编码。
- `seed/src/bin/cpc/mdl.rs`：Elias gamma、float32 位码、prequential 结构事务。
- `seed/src/bin/cpc/tests.rs`：单元测试与能力验收。

代码模块只是实现切分；模型只有一个状态 \(S_t=(V_t,E_t,\Lambda_t)\) 和一个更新律 \(U\)。

## 2. 冻结常量

```text
DIM=32
OBS_DIM=16
GOAL_DIM=16
ACTION_KINDS=5
BPTT_WINDOW=32
MDL_INTERVAL=4096
MDL_MAX_CANDIDATES=32
MDL_MAX_SUBGRAPH=4
VALIDATION_BLOCKS=4
VALIDATION_BLOCK_SIZE=1024
LEARNING_RATE=1e-3
WEIGHT_DECAY=1e-4
GRAD_CLIP=1.0
REPLAY_RATIO=0.25
```

这些是 v1 资源合同，不是能力上限。修改必须升规格版本并重跑全部验收。

## 3. 核心数据结构

### 3.1 图状态

```rust
struct Node {
    value: Vec<f32>,   // DIM
    uses: u64,
}

struct Edge {
    from: usize,
    to: usize,
    weight: f32,
    uses: u64,
}

struct TraceRecord {
    state: Vec<Node>,
    observation: Vec<f32>,
    action: Action,
    goal: Vec<f32>,
    next_observation: Vec<f32>,
}

struct GraphState {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    trace: Vec<TraceRecord>,
}
```

初始只有一个零向量节点，边与 trace 为空。对象、关系、程序都只能是节点/边/子图。

### 3.2 动作

```rust
struct Action {
    kind: usize,   // 0 WAIT, 1 BODY_LEFT, 2 BODY_RIGHT, 3 OBJECT_LEFT, 4 OBJECT_RIGHT
    target: usize, // object slot, WAIT/BODY 时为 0
}
```

动作编码为 5 维 one-hot(kind) + 4 维 one-hot(target)，共 9 维。

### 3.3 模型参数

```rust
struct CpcModel {
    slot_encoder: Linear,     // 3 -> DIM
    body_encoder: Linear,     // 4 -> DIM
    node_update: Mlp,          // [DIM node, DIM slot, 9 action] -> DIM
    edge_scorer: Mlp,          // [DIM, DIM, 9 action] -> 1
    query: Linear,             // [DIM slot, 9 action] -> DIM
    decoder: Mlp,              // DIM -> OBS_DIM
    goal_encoder: Linear,      // GOAL_DIM -> DIM
    optimizer: AdamW,
}
```

所有参数属于同一个 \(\theta\)。目标奖励直接使用解码后观测与目标的负 MSE，不设独立奖励网络。

## 4. 观测与世界

### 4.1 观测编码

`OBS_DIM=16`：

- 4 维身体位置 one-hot；
- 4 个物体槽各 3 维：present、attr、pos/3。

物体槽顺序在训练中随机排列，模型必须对置换等变。

### 4.2 世界状态

```rust
struct WorldState {
    body_pos: u8,             // 0..3
    objects: Vec<WorldObject>,// 4 个，pos 0..3, attr 0/1, present bool
    time: u64,
}
```

### 4.3 转移

- WAIT：状态不变；
- BODY_LEFT/RIGHT：身体位置环上移动；
- OBJECT_LEFT/RIGHT：目标物体位置环上移动，身体跟随到物体新位置；
- 所有动作时间加 1；
- 观测在动作后重新编码。

## 5. 统一更新 \(U\)

### 5.1 编码

1. 将观测拆为身体向量与物体槽向量。
2. `body_encoder` 得全局节点 proposal。
3. 每个物体槽经 `slot_encoder` 得槽 proposal。

### 5.2 绑定

1. 计算每个槽 proposal 与现有节点的余弦相似度。
2. 按相似度做一对一贪心匹配。
3. 匹配成功：用对应节点、槽 proposal、上一动作更新该节点。
4. 未匹配：提出新节点候选，交给 MDL 事务决定是否提交。
5. 身体 proposal 更新索引 0 的全局节点。

节点更新：

\[
v_i'=\tanh(W_vv_i+W_oo_i+W_aa+b)
\]

### 5.3 关系

对每对节点计算：

\[
e_{ij}=\sigma(W_e[v_i',v_j',a]+b_e)
\]

边只由统一更新产生，不预设关系类型。低使用边由 MDL 剪枝。

### 5.4 读出

查询向量：

\[
q=W_q[o_{\rm current},a]
\]

注意力：

\[
\alpha_i=\operatorname{softmax}_i(q^\top v_i'),\qquad z=\sum_i\alpha_i v_i'
\]

### 5.5 预测

\[
\hat o_{t+1}=W_dz+b_d
\]

训练损失为下一观测 MSE。策略不单独训练：对每个候选动作执行一次 \(U\) 的转移/读出，选预测观测最接近目标的动作。

## 6. 反向传播

- 使用 32 事件截断 BPTT；
- 每窗保存节点更新、边注意力、解码激活；
- 梯度链：decoder → readout attention → node update → slot/body encoder；
- 边注意力梯度回传到节点更新；
- 跨窗保留数值状态，不保留无限跨度梯度；
- 梯度范数裁剪 1.0，AdamW 更新。

## 7. 二部分 MDL

### 7.1 码长

```text
L(k) = EliasGamma(node_count) + EliasGamma(edge_count) + EliasGamma(program_count)
L(theta|k) = float32_bit_length(parameter_count)
L(D|k,theta) = NLL_bits
```

参数序列化顺序固定：slot_encoder、body_encoder、node_update、edge_scorer、query、decoder、goal_encoder。

### 7.2 结构事务

每 4096 事件生成最多 32 个候选：新节点、新边、重复子图压缩、低贡献删除。对每个候选：

1. 在训练缓冲上拟合；
2. 顺序编码 4 个验证块；
3. 比较总码长；
4. 仅当总码长严格下降才提交。

### 7.3 程序子图

当 trace 中同一动作子序列重复出现且长度 ≤4 时，提出程序节点候选。程序节点只存子图代码，执行时展开为同一 \(U\) 的连续动作，不调用独立策略网络。

## 8. 训练循环

1. 初始化一个世界与一个图状态。
2. 每拍读取观测。
3. 模型预测下一观测，与真实下一观测计算损失。
4. 反向传播更新参数。
5. 模型式规划选择动作。
6. 环境执行动作，返回真实观测。
7. 追加 trace，执行 MDL 事务。
8. 每 4096 事件在验证世界上评估并保存最佳 checkpoint。

训练只使用真实环境反馈，不使用任务答案或教师动作。

## 9. 预注册验收

### 9.1 单元测试

- 前向形状与有限值；
- 动作改变下一观测预测；
- 物体槽置换等变；
- 新节点 MDL 接纳/拒绝；
- 程序子图 MDL 接纳/拒绝；
- checkpoint 逐位恢复；
- 32 事件 BPTT 梯度有限差分。

### 9.2 能力测试

- **组合泛化**：训练部分属性—位置组合，测试未见组合；NLL 至少优于最强基线 0.10 bits/event，exact 至少高 10 个百分点。
- **未见干预**：随机 do 动作与反事实对；NLL 至少低 0.10 bits/event。
- **同构迁移**：置换物体槽或更换表面编码；达到同等性能所需经历至少少 2 倍。
- **保持**：学新世界后旧世界退化不超过 0.05 bits/event。
- **强基线**：查找表、最近邻、完整回放、no-action、随机策略、冻结对照。
- **负对照**：打乱动作—后果、打乱物体关系后必须失效。

测试 trace 禁止进入回放、检索或结构候选缓冲。

## 10. CLI

```text
cpc train --events N --state PATH --seed S
cpc eval --state PATH --split valid|test
cpc inspect --state PATH
cpc test-battery --state PATH
```

## 11. 停止条件

- 组合泛化只能记忆训练组合；
- 迁移依赖物体槽顺序或任务 ID；
- 干预预测不优于 no-action；
- 程序增长不能通过 prequential MDL；
- 保持只能靠无限回放；
- 需要修改预注册判据才能通过。

任一出现，停止实现并回到 `CAUSAL_CORE.md`，不进入正式长训。
