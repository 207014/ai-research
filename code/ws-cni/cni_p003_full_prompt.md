# CNI-X Event Store 合同冻结（P0-03）

## 项目背景

CNI-X 是一个以计算机原生能力为基础的持续运行系统。状态、事件、程序、验证、资源调度、快照与受控结构演化是智能的主要载体。神经网络只是可替换的提议组件，不是系统本体。

系统内部模块：cni-supervisor、cni-runtime、Event Store、CNI IR(L0/L1/L2/L3)、State Materializer、Fact Store、Skill Store、Scheduler、Permission Manager、WASM Executor、Verifier、Checkpoint and Recovery、Teacher Adapter、cni-evaluator。

Event Store 是唯一历史真相。所有重大状态变化必须先形成事件，再由 State Materializer 生成当前状态。

## 现有设计（不可推翻的前置约束）

### 第 6 章 Event Store 与状态

```text
## 6. Event Store 与状态

Event Store 是唯一历史真相。所有重大状态变化必须先形成事件，再由 State Materializer 生成当前状态。

事件最低字段：

~~~text
seq
event_id
event_type
runtime_id
wall_time
life_time
source_type
source_id
parent_event_id
correlation_id
payload
payload_hash
schema_version
importance
confidence
created_at
~~~

约束：

- SQLite WAL 作为在线事件账本；
- 只有一个 EventWriter 写入；
- 其他模块通过队列提交事件；
- event_id 使用时间有序且全局唯一的 ID；
- seq 用于重放和快照边界；
- 物化索引和缓存可以删除并重建；
- 大型媒体、模型和快照进入内容寻址 Blob Store；
- Parquet 只能作为导出和归档格式；
- 任何重放失败必须停止恢复并报告，不得静默跳过。

wall_time 表示现实时间，life_time 表示运行体实际活跃的逻辑时间。关机期间 wall_time 可以推进，life_time 不自动推进。

```

### 第 17.1 节 Event Store 接口

```text
### 17.1 Event Store 接口

~~~text
append(event_request) -> append_receipt | store_error
read(seq_range) -> event_stream | store_error
replay(from_seq, reducer) -> materialized_state | replay_error
create_snapshot(state, last_seq) -> snapshot_ref | store_error
verify(snapshot_ref) -> verification_result
~~~

append 只接受带 schema、payload_hash、causation_id、correlation_id 和 idempotency_key 的请求。事件写入成功后返回唯一 seq。重复 idempotency_key 必须返回原回执，不得产生第二个事件。

### 17.2 IR 接口

~~~text
parse_input(input_event) -> L0/L1/L2 candidate
validate(ir) -> valid_ir | validation_error
lower(l2_request) -> L3 candidate | lowering_error
validate_l3(l3_request) -> approved_l3 | policy_input_error
~~~

parse、validate 和 lower 是纯函数优先的边界。它们不得直接写数据库、执行程序或调用外部网络。

### 17.3 Skill 接口
```

### 第 18 章 事件类型与状态变化

```text
## 18. 事件类型与状态变化

事件类型采用唯一命名空间。第一阶段只允许以下类型：

~~~text
input.received
command.accepted
command.rejected
goal.created
goal.cancelled
ir.created
ir.rejected
skill.lookup
teacher.requested
teacher.proposed
candidate.created
candidate.rejected
verification.started
verification.finished
skill.promoted
skill.rolled_back
execution.requested
execution.started
execution.result
execution.trapped
budget.exhausted
permission.denied
checkpoint.created
restore.started
```



###

# 本次任务

任务 ID：P0-03
任务名称：冻结 Event Store 事件合同
依赖：P0-02（已完成）
唯一交付物：事件 schema 和重放合同
验收条件：字段、哈希、幂等、单写者、重放失败行为明确

## 你必须遵守的工程铁律

1. 一个东西只能有一个版本、一个名字、一份实现
2. 代码/文件/对象禁止版本后缀
3. 改就直接覆盖，不建副本、不建备份、不建 _old/_new
4. 同一概念只允许一个名字，禁止同义别名
5. 发现问题改源头定义，禁止在调用处打补丁
6. 每个任务只产生一个交付物
7. 复杂核心路径必须一次做对，不允许反复打转

## 输出要求

只输出冻结后的合同文本本身，不要写开场白，不要解释思路。
用 Markdown，结构如下：

## 事件 Schema
定义 Event 的完整字段表（字段名、类型、必填、约束、说明）。
必须覆盖设计已给出的最低字段集，并说明哪些字段是新增的、为什么需要。

## 哈希合同
payload_hash、event_id、因果链（parent_event_id / causation_id）的具体计算规则：
用什么算法、输入拼接顺序、哪些字段参与、哪些不参与。

## 幂等合同
idempotency_key 的生成规则、作用域、存储位置、重复请求的行为定义、保留期。

## 单写者合同
EventWriter 的唯一性保证、fencing token 机制、租约失效时的行为、写入失败的 fail-closed 规则。

## 重放合同
replay 的输入输出、确定性保证、重放失败时的行为（必须 fail-closed，不得静默跳过）、
快照边界、状态物化的一致性判据。

## 不变量
列出本次冻结的、可被自动验证的不变量清单，每条给出可执行的判据。
