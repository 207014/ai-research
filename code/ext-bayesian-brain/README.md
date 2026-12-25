# Brain3（小梦）

一个模型、一个 checkpoint、一条连续思想时间线；深度=内部 tick，事实在外部记忆，规则在权重。

## 当前入口

- 设计与约束：[唯一设计文档](docs/BRAIN3_ARCHITECTURE.md)。保持同一个 F、同一条状态时间线，不用外部条件触发器替代模型能力。
- 任务、完成情况和剩余缺口：[项目施工表](docs/PROJECT_ROADMAP.md)，唯一进度来源。
- 统一课程的执行参数与操作：[训练计划](docs/UNIFIED_TRAINING_PLAN.md)；当前准入证据：[本地准备回执](docs/LOCAL_TRAINING_READINESS.json)。训练器会再次核对真实硬件回执。
- 源码审查证据和适用边界：[代码逻辑审查](docs/CODE_LOGIC_AUDIT.md)。接口与检查通过不等于模型已学会，也不证明最终目标必然实现。

运行只从 `brain3.load_current()` 加载唯一 `checkpoints/brain3.pt`，训练只从 `train_current.ps1` 调度。源码版本以 Git 为准，不在首页另行维护容易过期的提交号或测试总数。

## 历史材料

旧课程状态、失败记录、过时入口与研究输出统一从[归档索引](docs/history/README.md)查阅。原交付包保存在 `history/2026-10-26/delivery/2026-10-26/`，用于溯源和恢复；其中源码及操作说明不适用于当前工作树。历史测试结果、旧 GPU 探针和旧训练状态均不授予当前训练资格。

## 禁止事项

- 不允许补丁/兼容分支/并行模块；直接改唯一实现。
- 训练前必须先修完所有已知接口断口，并冻结验收；不用半成品训练。
