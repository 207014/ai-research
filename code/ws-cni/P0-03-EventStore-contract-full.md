# Event Store 事件合同（P0-03 冻结版）

## 事件 Schema

### 字段表

| 字段 | 类型 | 必填 | 约束 | 说明 |
|------|------|------|------|------|
| seq | int64 | 必填 | 单调递增，全局唯一，写入后不可变 | 重放与快照边界的逻辑顺序号 |
| event_id | string (40 hex) | 必填 | 时间有序 + 全局唯一 | 事件的全局标识 |
| event_type | string | 必填 | ∈ 允许命名空间（第 18 章） | 事件类型 |
| runtime_id | string | 必填 | 非空 | 产生事件的运行体标识 |
| wall_time | uint64 | 必填 | ≥ 0 | 事件落盘时的现实时钟时间 |
| life_time | uint64 | 必填 | ≥ 0 | 运行体实际活跃的逻辑时间 |
| source_type | string | 必填 | 非空 | 事件来源类别 |
| source_id | string | 可选 | - | 来源子标识 |
| parent_event_id | string | 必填 | 指向已存在事件 | 直接因果父事件 |
| causation_id | string | 必填 | 指向因果链根 | 逻辑操作的因果根事件 |
| correlation_id | string | 必填 | 指向逻辑分组 | 同一逻辑操作的事件分组 |
| payload | bytes | 必填 | 非空 | 事件数据 |
| payload_hash | string (hex) | 必填 | SHA-256 | payload 的哈希 |
| schema_version | string | 必填 | 语义版本 | 该事件遵循的数据契约版本 |
| importance | int8 | 必填 | [0, 255] | 事件重要性 |
| confidence | decimal | 必填 | [0.0, 1.0] | 事件可信度 |
| idempotency_key | string | 可选 | 唯一约束 (runtime_id, idempotency_key) | 幂等键 |
| record_hash | string (hex) | 必填 | 全字段完整性指纹 | 整行完整性校验 |
| created_at | uint64 | 必填 | ≥ wall_time | 事件被创建的规范化时间戳 |

### 新增字段及必要性

| 新增字段 | 为什么需要 |
|---------|-----------|
| causation_id | 第 17.1 章 append 显式接受 causation_id；用于区分「因果链根事件」与「直接父事件」，支撑因果链追溯与重放顺序校验 |
| idempotency_key | 第 17.1 章 append 显式接受 idempotency_key；用于重复请求去重并返回原回执 |
| record_hash | 支撑重放 fail-closed：在 payload_hash 之外提供整行完整性指纹，用于识别记录级损坏与篡改 |

### 字段区分说明

- wall_time 与 created_at 是两个不同概念：wall_time 为现实时钟时间（关机期间可推进），created_at 为规范化创建时间戳（用于索引与查询），二者取值一致但用途不同，不合并。

## 哈希合同

### payload_hash

- 算法：SHA-256
- 输入：规范化后的 payload 字节
  - JSON：递归排序键、去除空白、UTF-8 编码
  - 二进制：按原字节
- 参与字段：仅 payload 内容
- 不参与字段：seq、event_id、schema_version、importance、confidence、record_hash 等任何元数据（元数据变更不触发重哈希）
- 输出：`"sha256:" + hex(SHA-256(canonical_payload))`，64 字符

### event_id

- 生成算法（时间有序 + 全局唯一）：

```
event_id = hex(unix_time_ns) || hex(node_id) || hex(monotonic_counter)
```

- 结构：

| 片段 | 含义 | 长度 |
|------|------|------|
| unix_time_ns | 64-bit 纳秒时间戳（排序前缀） | 16 hex |
| node_id | 32-bit 写入节点标识 | 8 hex |
| monotonic_counter | 节点内单调递增计数器 | 16 hex |

- 保证：时间有序（时间前缀）+ 全局唯一（node_id + 计数器）
- 不参与哈希计算的字段：event_id 本身不参与 payload_hash

### 因果链（parent_event_id / causation_id）

- parent_event_id：直接父事件的 event_id；根事件可为空
- causation_id：因果链根事件的 event_id；根事件可为空
- 校验规则：
  - parent_event_id 与 causation_id（非空时）必须指向 store 中已存在的事件
  - seq(parent_event_id) < seq(current)
  - seq(causation_id) ≤ seq(parent_event_id)
  - 根事件：parent_event_id 为空，且 causation_id 指向自身

## 幂等合同

### idempotency_key 生成规则

- 由提交方在 append 前生成，或按下列规范派生：

```
idempotency_key = "sha256:" + hex(SHA-256(
    runtime_id || event_type || source_id || payload_hash || correlation_id
))
```

- 非空才生效；为空则本次请求不进入幂等保护

### 作用域

- 作用域 = (runtime_id, idempotency_key)
- 跨 runtime 不互斥，避免跨运行体误去重

### 存储位置

- 作为事件字段持久化
- 在 (runtime_id, idempotency_key) 上建立唯一索引

### 重复请求行为

- 命中已有 idempotency_key：返回原始 append_receipt（含原 seq），不产生第二个事件
- 未命中：创建事件，写入成功后登记 idempotency_key → seq 映射

### 保留期

- idempotency_key 映射随 originating event 的保留期保留
- 事件删除后额外保留 grace 窗口（7 天），用于捕获延迟重复请求
- grace 期满后随压缩清除

## 单写者合同

### EventWriter 唯一性保证

- 任一时刻仅一个 EventWriter 持有有效写租约
- 租约通过协调器/写锁获取，写入前必须持有

### fencing token 机制

- 每个 Writer 获取单调递增的 fencing token
- 写入时携带 token；较低 token 的写入被拒绝（fencing）
- token 由租约授予，不可伪造、不可复用

### 租约失效行为

- 租约丢失或过期：Writer 立即停止写入（fail-closed）
- 新 Writer 必须获取更高 token 后方可写入
- 失效租约的残留写入一律被 fence 拒绝

### 写入失败 fail-closed 规则

- 任何写入失败：停止写入，不静默继续
- 不产生部分事件、不产生第二个事件
- 向调用方报告 store_error

## 重放合同

### 输入输出

- 签名：`replay(from_seq, reducer) -> materialized_state | replay_error`
- 输入：起始 seq + reducer 函数
- 输出：物化状态 或 replay_error

### 确定性保证

- 按 seq 升序应用事件
- 同一事件流 + 同一 reducer → 同一物化状态
- 外部随机性（如有）必须使用确定性种子

### 重放失败行为（fail-closed）

- 任何重放错误：立即停止并报告 replay_error
- 不得静默跳过任何事件
- 已产生的部分状态整体丢弃

### 快照边界

- 重放可从「快照 + 快照 last_seq 之后的事件」恢复
- 快照捕获 last_seq 时刻的状态
- 仅 Parquet 作为导出/归档格式，在线账本为 SQLite WAL

### 状态物化一致性判据

- 物化状态必须与已应用的全部事件一致
- verify(snapshot_ref) 必须确认完整性（record_hash / payload_hash 校验通过）

## 不变量

| 编号 | 不变量 | 可执行判据 |
|------|--------|-----------|
| I-01 | seq 单调性 | 对任意 i：seq_i > seq_{i-1} |
| I-02 | event_id 全局唯一 | COUNT(event_id) == COUNT(DISTINCT event_id) |
| I-03 | 幂等去重 | 不存在 (runtime_id, idempotency_key) 相同但 seq 不同的两个已提交事件 |
| I-04 | payload_hash 完整性 | 对每条事件：SHA-256(canonical(payload)) == stored payload_hash |
| I-05 | record_hash 完整性 | 对每条事件：hash(all_fields) == stored record_hash |
| I-06 | 因果链有效 | parent_event_id / causation_id（非空）指向已存在事件，且 seq(parent) < seq(current)，seq(causation) ≤ seq(parent) |
| I-07 | 单写者 | 仅持有最高 fencing token 的 Writer 写入；更低 token 的写入被 fence 拒绝 |
| I-08 | 幂等回执 | 对已有 idempotency_key 的 append 返回原 seq 回执，store 事件计数不变 |
| I-09 | 重放确定性 | 相同事件流 + 相同 reducer → 相同物化状态 |
| I-10 | 重放 fail-closed | 重放错误中止并上报，部分状态丢弃，无静默跳过 |
| I-11 | 快照边界一致 | snapshot_state + replay(after last_seq) == full_replay_state |
| I-12 | 契约版本一致 | store 中全部事件的 schema_version 与当前冻结契约兼容 |