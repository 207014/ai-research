# P0-03 Event Store 事件合同（冻结版）

> 本文件是 Event Store 事件合同的冻结基线。冻结后，任何字段的增删改、哈希算法变更、重放语义调整，均视为契约变更，须走独立变更任务，不得在本基线上静默漂移。

## 事件 Schema

### Event 字段表

| 字段 | 类型 | 必填 | 约束 | 说明 |
|------|------|------|------|------|
| seq | int64 | 运行时生成 | 全局单调递增；不可由调用方指定；不可复用 | 事件入账顺序号，重放与快照边界的核心锚点。 |
| event_id | string | 运行时生成 | 时间有序 + 全局唯一（见哈希合同） | 事件不可变身份标识。 |
| event_type | string | 是 | 唯一命名空间；仅允许白名单（见第 18 章） | 事件分类，写入前须校验。 |
| runtime_id | string | 是 | 运行时全局唯一；写入后不可变 | 归属标识，用于作用域与 fencing。 |
| wall_time | int64 | 是 | 现实时间，单位纳秒；允许回退（由时钟源保证单调性另述） | 现实时间戳。关机期间可推进。 |
| life_time | int64 | 是 | 逻辑时间；关机不自动推进 | 运行体实际活跃的逻辑时间。 |
| source_type | string | 是 | 枚举：`system` / `module` / `external` / `agent` | 事件来源分类。 |
| source_id | string | 条件必填 | `source_type == agent` 时必填 | 来源子实体标识；非 agent 来源可为空。 |
| parent_event_id | string | 条件必填 | 有直接前驱事件时必填；根事件为空 | 本事件直接因果前驱的 event_id。 |
| causation_id | string | 条件必填 | 属于某条因果链时必填；独立事件为空 | 该事件所在因果链的根 event_id。 |
| correlation_id | string | 是 | 请求关联标识；幂等与因果追踪共用 | 跨事件请求关联。 |
| payload | bytes | 条件必填 | `event_type` 允许空 payload 时可不填 | 事件负载，二进制或 JSON。 |
| payload_hash | hex-string(64) | 是 | SHA-256，见哈希合同 | 负载与内容字段的完整性指纹。 |
| schema_version | int | 是 | 与 Event Schema 冻结版本对齐 | 负载 schema 版本，变更时须递增。 |
| importance | int8 | 是 | 范围 `[-128, 127]`；写入后不可变 | 事件重要性等级。 |
| confidence | decimal(4) | 是 | 范围 `[0.0000, 1.0000]`；写入后不可变 | 事件置信度。 |
| created_at | int64 | 是 | 纳秒；写入时由系统赋值 | 物理创建时间戳。 |
| idempotency_key | hex-string(32) | 条件必填 | 见幂等合同 | 去重键。 |

### 新增字段及必要性

- **causation_id（新增）**：最低字段集未包含。用于区分「直接前驱」与「因果链根」。`parent_event_id` 只能表达相邻因果，无法表达「本事件源自哪一条推理链的起点」。教师提议、候选生成、执行追踪等长链场景必须能回溯到根事件，故新增。
- **schema_version（已在最低字段集，但语义强化）**：最低