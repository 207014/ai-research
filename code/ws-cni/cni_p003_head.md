# CNI-X Event Store 合同冻结（P0-03）

## 项目背景

CNI-X 是一个以计算机原生能力为基础的持续运行系统。状态、事件、程序、验证、资源调度、快照与受控结构演化是智能的主要载体。神经网络只是可替换的提议组件，不是系统本体。

系统内部模块：cni-supervisor、cni-runtime、Event Store、CNI IR(L0/L1/L2/L3)、State Materializer、Fact Store、Skill Store、Scheduler、Permission Manager、WASM Executor、Verifier、Checkpoint and Recovery、Teacher Adapter、cni-evaluator。

Event Store 是唯一历史真相。所有重大状态变化必须先形成事件，再由 State Materializer 生成当前状态。

## 现有设计（不可推翻的前置约束）

### 第 6 章 Event Store 与状态

```text
EVENT_MIN_FIELDS_PLACEHOLDER
```

### 第 17.1 节 Event Store 接口

```text
IFACE_PLACEHOLDER
```

### 第 18 章 事件类型与状态变化

```text
EVENT_TYPES_PLACEHOLDER
```

