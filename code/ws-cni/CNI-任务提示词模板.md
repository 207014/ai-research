下面是一个真实项目的全部三个文件。请严格按项目自己的规则办事。

=== FILE: CNI-X-工程铁律.md ===
# CNI-X 工程铁律

这些规则是项目执行合同，优先于临时便利和局部实现偏好。

1. 项目表是唯一进度来源。禁止自行增加、合并、跳过、重排任务。
2. 一个东西只能有一个版本、一个名字、一份实现。
3. 版本由 Git 管，代码里禁止任何版本后缀。
4. 改就直接覆盖原文件，不建副本、不建备份、不建 _old、_new。
5. 同一概念只允许一个名字，禁止同义别名和局部重命名。
6. 改问题改源头定义，禁止在调用处打补丁绕过。
7. 逻辑和代码都没有问题仍然出问题，说明是设计问题；停止测试，回到设计。
8. 读代码能发现的问题，禁止用反复跑测试代替阅读。
9. 每次只推进一个任务，WIP=1。
10. 验证只做一次；不过就修，过了就停。
11. 子代理产出必须验收，读 diff，只看退出码；不合格打回，两次不行主代理接手。
12. 复杂、核心、关键路径和子代理无法完成的工作必须由主代理完成。
13. 发现重复实现、版本后缀或同义别名，立即停止，列清单，选唯一，删除其余，全局替换引用，编译一次，测试一次。
14. 主线必须始终有一个能运行的绿色提交。
15. 禁止用“探索”“对比”“再验证”作为产出。
16. 禁止在同一个问题上反复打转超过 30 分钟。
17. 禁止一天结束没有推进。
18. 禁止自动开始下一个任务前不更新任务表、不提交 Git。
19. 只有触发升级条件才停下来问人，其余全程自己推进到完成。
20. 项目完成标准全部满足，才算完成。

## 执行落点

- CNI-X-项目表.md 是唯一进度来源。
- CNI-X-设计总图.md 是唯一架构设计来源。
- CNI-X-工程铁律.md 是唯一执行规则来源。
- Git 是唯一版本来源。
- 任务表中的任务 ID 是唯一任务身份。
- 代码、目录、服务和能力对象禁止通过版本后缀制造第二份实现。

=== END FILE ===

=== FILE: CNI-X-项目表.md ===
# CNI-X 项目表

## 项目控制

- 项目名称：CNI-X
- 进度唯一来源：本文件
- 当前任务：P0-02 设计补充：Adaptive State、身份/事件完整性、候选边界、独立评估和外部项目审计（ACTIVE，全面审计修订）
- WIP：1
- 当前分支：main
- 版本管理：Git
- 自动开始下一任务：当前任务完成、任务表已更新并提交 Git 后，允许按顺序自动开始；不得跳过或重排
- 任务推进顺序：严格按本表自上而下

状态只允许使用：

~~~text
PENDING   尚未开始
ACTIVE    当前唯一进行中的任务
BLOCKED   触发升级条件，等待处理
DONE      已完成并已提交
REJECTED  验收不合格，必须回到同一任务修复
~~~

任何时刻最多一个 ACTIVE。任务完成后，必须先把本表更新为 DONE，提交 Git，再按本表顺序自动开始下一任务。只有触发“升级条件”才停止并请求人工决定。

## 验收状态

| ID | 阶段 | 任务 | 依赖 | 状态 | 唯一交付物 | 验收条件 |
|---|---|---|---|---|---|---|
| P0-01 | P0 | 建立设计基线、Git 仓库和项目治理文件 | 无 | DONE | 设计总图、项目表、工程铁律 | Git 仓库存在；命名、版本、进度来源唯一；文档可读；提交成功 |
| P0-02 | P0 | 冻结唯一词汇、对象边界和不变量 | P0-01 | ACTIVE | 设计总图中的唯一词汇、模块接线、数据合同和不变量 | 全面审计发现的 Fact schema、主体/实例身份、Event Store 哈希链、候选写入边界、cni-policy 三阶段、信息增益公式、独立结果旁证和跨项目可复用机制修正后，P0-02 完成判据全部满足 |
| P0-03 | P0 | 冻结 Event Store 事件合同 | P0-02 | PENDING | 事件 schema 和重放合同 | 字段、payload_hash、prev_event_hash、event_hash、幂等、单写者、重放失败行为明确 |
| P0-04 | P0 | 冻结 CNI IR 合同 | P0-02 | PENDING | L0/L1/L2/L3 schema 与校验规则 | 层级职责唯一；L3 不接受未验证输入；迁移规则明确 |
| P0-05 | P0 | 冻结资源、权限、WASM 和回滚合同 | P0-02 | PENDING | 权限、预算、执行、回滚规则 | 每个行动有权限和预算；V0/V1/V2 三阶段检查；生成程序默认沙箱；失败可回滚 |
| P0-06 | P0 | 冻结 CNI-Bench、独立 Evaluator 和证据等级 | P0-03,P0-04,P0-05 | PENDING | 基线、密封数据集、独立评估器、指标和报告格式 | exact、parameter、paraphrase、held-out、negative、compositional、Teacher-free、independent_result 旁证和系统调用审计明确 |
| P1-01 | P1 | 实现 Event Store 单写者、持久身份、实例租约和追加账本 | P0-03 | PENDING | 唯一 Event Store、identity manifest 与 Supervisor 租约实现 | 追加、身份绑定、幂等、fencing、校验、查询和故障停止行为符合合同 |
| P1-02 | P1 | 实现事件重放和 State Materializer | P1-01 | PENDING | 唯一重放器与物化状态 | 从空状态重建结果与在线状态一致 |
| P1-03 | P1 | 实现 L1/L2/L3 IR 验证器 | P0-04,P1-01 | PENDING | 唯一 IR 校验器 | 合法输入通过；污染、越权、错误 schema 被拒绝 |
| P1-04 | P1 | 实现 WASM Executor 资源和能力限制 | P0-05,P1-03 | PENDING | 唯一 WASM 执行器 | fuel、内存、截止时间、文件和网络能力可限制 |
| P1-05 | P1 | 实现 Fact Store 和 Skill Store | P0-03,P0-04 | PENDING | 唯一事实与技能存储 | provenance、版本指针、状态和回滚字段完整 |
| P1-06 | P1 | 实现 Teacher Adapter 和候选记录 | P0-04,P0-05,P0-06 | PENDING | 唯一 Teacher 接口 | Teacher 只能提交候选，不能直接写永久状态 |
| P1-07 | P1 | 实现确定性程序编译和 cni-compiler verifier | P0-05,P1-03,P1-04,P1-05,P1-06 | PENDING | 唯一程序编译和验证链 | 单元、属性、模糊和 held-out 结果可记录 |
| P1-08 | P1 | 实现 JIT Graduation 闭环 | P1-06,P1-07 | PENDING | Teacher 到可复用 Skill 的唯一闭环 | 首次候选可验证晋级；后续复用不调用 Teacher |
| P1-09 | P1 | 完成第一阶段 CNI-Bench 和独立评估 | P0-06,P1-08 | PENDING | 独立评估器、基准报告和可重放运行 | 正确率、复用率、Teacher 调用、系统调用、资源和回滚指标齐全 |
| P2-01 | P2 | 实现 Life Clock、Persistent Identity 校验、Adaptive State Layer 基础和事件触发 | P1-02 | PENDING | 唯一生命运行状态与 Adaptive State 归约 | wall time、life time、身份连续；状态变量有边界、方程、来源和回放结果 |
| P2-02 | P2 | 实现 Goal、Commitment、循环记忆、Oscillator Bank 和有限调度 | P2-01 | PENDING | 唯一目标调度器与循环记忆 | 目标有所有者、预算、成功测试、过期和最大尝试数；振荡器可重放且不越权 |
| P2-03 | P2 | 实现 Checkpoint、Pause、Suspend、Restore、fencing 和 Adaptive State 恢复 | P2-01,P1-02 | PENDING | 唯一快照与恢复链 | 关机、恢复、租约、重放、Adaptive State 和不变量校验有效 |
| P2-04 | P2 | 完成连续运行与 Adaptive State 基准 | P2-02,P2-03 | PENDING | Life Bench 与状态机制报告 | 跨重启目标、身份、技能、习惯化、敏感化、振荡器和循环记忆状态一致 |
| P3-01 | P3 | 实现 Trace 归档和失败聚类 | P1-08,P2-04 | PENDING | 唯一 Trace 分析链 | 失败可按原因聚类且有来源 |
| P3-02 | P3 | 实现 Skill 组合候选生成 | P3-01 | PENDING | 唯一组合器 | 组合候选拥有输入、输出、前置和后置条件 |
| P3-03 | P3 | 实现 MDL 候选、Expression Tag 和 held-out 抽象验证 | P3-02,P0-06 | PENDING | 抽象与表达门控验证报告 | 压缩收益、未见任务收益、门控回滚和继承证据同时成立才晋级 |
| P3-04 | P3 | 完成结构性学习基准 | P3-03 | PENDING | Emergence Bench 报告 | 无完整 Teacher 解法的新组合可重放并复现 |
| P4-01 | P4 | 冻结 Environment Adapter 与 Stigmergy Manager 合同 | P2-04 | PENDING | 环境接口、标记合同和快照合同 | observe、act、snapshot、restore、validate、标记 TTL、权限、冲突和清理唯一明确 |
| P4-02 | P4 | 实现确定性模拟环境 | P4-01 | PENDING | 唯一模拟环境 | 状态、动作、结果、扰动和回放确定 |
| P4-03 | P4 | 接入 方块世界游戏 结构化接口与环境标记 | P4-01,P4-02 | PENDING | 唯一 方块世界游戏 Adapter 与 Stigmergy 实现 | 环境状态、动作回执、标记创建、观察、过期和冲突可验证 |
| P4-04 | P4 | 完成环境适应、故障注入和 Stigmergy 基准 | P4-03 | PENDING | World/Life/Mark 组合报告 | 环境变化、失败、恢复、技能迁移和外部记忆边界可测 |
| P5-01 | P5 | 冻结 Neural Runtime 边界 | P3-04,P4-04 | PENDING | Neural Runtime 合同 | 神经输出只能进入提议或残差接口 |
| P5-02 | P5 | 实现 Neural Skill 隔离、Expression Tag 和降级 | P5-01 | PENDING | 唯一 Neural Skill 运行链 | 活跃数量、VRAM、门控、fallback、继承和回滚受限 |
| P5-03 | P5 | 实现 Neural Candidate 离线晋级 | P5-01,P5-02 | PENDING | 唯一神经组件更新流程 | 沙箱、回归、资源和安全门槛完整 |
| P5-04 | P5 | 完成持续学习和遗忘基准 | P5-02,P5-03 | PENDING | Forgetting Bench 报告 | 新技能增加后旧能力满足保留阈值 |
| P6-01 | P6 | 冻结多模态到 L0 的适配合同 | P5-04 | PENDING | 多模态输入合同 | 各模态引用统一世界对象且可追溯 |
| P6-02 | P6 | 接入视觉适配器 | P6-01 | PENDING | 唯一视觉适配器 | 输出 L0，不能直接触发 L3 |
| P6-03 | P6 | 接入声音和连续视频适配器 | P6-01,P6-02 | PENDING | 唯一音视频适配器 | 时间、来源和残差可回放 |
| P6-04 | P6 | 冻结跨身体适配合同 | P6-01 | PENDING | Embodiment Adapter 合同 | 身体变化不破坏身份、技能和事件历史 |
| P6-05 | P6 | 完成最终系统验收 | P6-02,P6-03,P6-04 | PENDING | 总体验收报告 | 项目完成标准全部满足并有绿色提交 |

## 任务推进规则

1. 开始任务前先读取本表，不从聊天记录或其他文档推断进度。
2. 只能把一个 PENDING 改为 ACTIVE，WIP 必须保持为 1。
3. 每个任务只产生本表列出的唯一交付物。
4. 每个任务只做一次规定验证；通过就停止，不重复跑。
5. 发现设计问题时回到源头合同，不在调用处加绕过补丁。
6. 发现重复实现、版本后缀或同义别名时，立即暂停当前任务，统一名称、删除重复实现、全局替换、编译一次、测试一次。
7. 每个任务完成后先更新本表，再提交 Git，之后才允许选择下一个任务。
8. 未触发升级条件时不询问用户；当前任务完成并提交后，按顺序自动开始下一项。
9. 复杂核心路径由主代理完成；子代理产出必须读 diff、检查退出码并验收。
10. 主线必须始终保持一个能运行的绿色提交。

## 升级条件

只有发生以下情况才停止并请求人工决定：

- 设计合同之间出现无法由现有规则消解的冲突；
- 需要删除用户已有数据或执行不可逆外部行动；
- 需要改变权限等级、外部写入范围或安全边界；
- 验收标准无法客观判断；
- 同一问题持续处理超过 30 分钟仍没有源头结论；
- 任务依赖缺失且无法通过本项目内的工作补齐。

## 任务施工协议

每一项任务都严格执行下面的顺序，当前任务卡中的步骤不能自行增删或交换：

1. 读取本文件当前行、依赖行和设计总图对应章节。
2. 检查工作区、当前分支和最近绿色提交；发现未提交改动先停。
3. 把当前行改为 ACTIVE、WIP 改为 1，先提交任务开始状态。
4. 只打开当前任务卡列出的输入文件和模块，不扩散修改范围。
5. 先写或修改源头合同，再写唯一实现；不在调用处绕过合同。
6. 每个接口先写失败路径、边界值、幂等和恢复行为，再写正常路径。
7. 只使用当前任务卡列出的验证命令或验收动作。
8. 验证失败时回到源头定义修复；验证成功后停止验证。
9. 直接覆盖唯一文件，不建立副本、备份或版本后缀。
10. 读取 diff，确认没有重复实现、同义名称和越界文件。
11. 把当前行改为 DONE 或 REJECTED，更新交付物和提交哈希。
12. 提交 Git，确认工作区干净；未触发升级条件时按顺序开始下一行。

任务卡中的“实现文件”是唯一允许的文件范围。未列出的文件必须保持不变，除非源头合同明确要求同时修改。

## 任务施工卡：P0 设计合同

### P0-01 建立设计基线

- 输入：空工作区。
- 实现文件：CNI-X-设计总图.md、CNI-X-项目表.md、CNI-X-工程铁律.md。
- 顺序：初始化 Git；写入唯一名称、项目表和铁律；创建 main；提交。
- 验收：三个文件存在；没有代码；main 有绿色提交；WIP 为 0。
- 禁止：开始 P0-02；建立第二份路线图或第二份进度表。

### P0-02 冻结唯一词汇、对象边界、不变量和 Adaptive State

- 输入：CNI-X-设计总图.md、CNI-X-工程铁律.md、当前项目表。
- 实现文件：只允许修改 CNI-X-设计总图.md 和 CNI-X-项目表.md。
- 顺序：统一模块名称；写模块所有者和禁止职责；写事件、IR、Fact、Skill、Goal、CapabilityToken、Execution 合同；写 Supervisor、Evaluator、Teacher-free、reconcile、fencing 和 Event Store 哈希链；修正 taint、WASM checked arithmetic、fresh fencing token、事件幂等和外部审计边界；写 cni-policy V0/V1/V2；写 Adaptive State 方程和参数；写 Program DSL 候选返回边界、Fact 预测、信息增益实验、MDL 抽象、Expression Tag、微生物机制证据、Stigmergy、独立结果旁证和基准；登记三个外部项目的吸收/拒绝边界；列出延期内容；做重复名称和旧字段检查。
- 验收：设计总图的 P0-02 完成判据全部满足；每个正式对象只有一个名字；Adaptive State 只有一个状态来源；Hypothesis/Unknown 不产生第二套对象；Event Store 哈希链、唯一 identity manifest、cni-policy V0/V1/V2、guest candidate 返回边界和 independent_result 旁证可施工；每个研究映射有可核实 DOI 和工程边界；Program 搜索在 Teacher-free 时有明确有限失败路径；三个外部项目的可复用机制均已登记且没有引入第二套对象；没有把生物类比或外部项目测试通过写成意识结论。
- 禁止：写实现代码；新增项目任务 ID；进入 P0-03。

### P0-03 冻结 Event Store 事件合同

- 输入：设计总图第 6、17.1、18、20、34 节。
- 实现文件：schemas/event.yaml。
- 顺序：定义事件头部；定义 payload、payload_hash、prev_event_hash、event_hash、causation、correlation、idempotency 和 fencing 字段；定义 EventWriter 在单写者事务内计算链头；定义未知事件、半写、磁盘满、重放失败和归档行为；定义 canonical serialization；写最小合法和非法样例。
- 验收：同一 idempotency_key 只能产生一个 seq；payload_hash、event_hash 和整条 prev_event_hash 链可校验；未知 schema 拒绝启动；事件可按 seq 重放；外部 intent 有 result 或 unknown 状态。
- 禁止：实现 Runtime；修改 IR、Skill 或权限 schema；用测试脚本代替 schema。

### P0-04 冻结 CNI IR 合同

- 输入：设计总图第 5、17.2、27.5 节。
- 实现文件：schemas/ir.yaml。
- 顺序：定义共同 Header；定义 L0、L1、L2、L3 payload；定义 trust、taint、uncertainty、loss 和 provenance；定义 lower 的允许转换；定义未知和假设不能晋级为事实的规则；定义 schema migration。
- 验收：每一级有唯一职责；L3 不能来自 tainted 输入；转换不丢失来源和不确定性；未知 schema 被拒绝；样例能通过结构校验。
- 禁止：定义 cni-neural；把 L0-L3 写成无损幻想；允许 IR 直接执行宿主命令。

### P0-05 冻结资源、权限、WASM 和回滚合同

- 输入：设计总图第 9、20、21、32、34、35 节。
- 实现文件：schemas/capability.yaml、schemas/execution.yaml。
- 顺序：定义 CapabilityToken 及唯一签发者；定义 CPU、内存、磁盘、网络、fuel、栈、输出和 deadline；定义 cni-policy V0_HARD_STOP、V1_CONTRACT、V2_AUTHORIZATION；定义 imports allowlist；定义 execution.requested durable outbox、receipt、unknown 和 reconcile；定义 Skill active pointer、shadow、canary 和 rollback。
- 验收：无 token 或无预算不能执行；默认拒绝网络、文件、时钟、随机数和宿主回调；unknown 不自动重试；候选不能改 Supervisor、cni-policy 或 IR；回滚指针原子切换。
- 禁止：接入真实网络或设备；把 WASM 沙箱当成唯一语义安全；允许 Runtime 自己发权限。

### P0-06 冻结 CNI-Bench、独立 Evaluator 和证据等级

- 输入：设计总图第 14、23、26、29、30、32 节。
- 实现文件：cni-bench 设计合同、Evaluator 设计合同和项目表本行交付物。
- 顺序：固定 B0-B6 证据阶梯；定义 sealed task、Teacher budget、资源预算和人工介入记录；定义 Teacher-only、Retrieval-only、无 cni-compiler、带 cni-compiler、主动实验基线；定义 independent_result 旁证及 before/action/after/source hash 绑定；定义系统调用和网络出口审计；定义失败报告。
- 验收：Evaluator 不能读内部计划或调用 Teacher；任务集可防污染；每项结果有 request_id、输入 hash、依赖指纹、旁证状态和可重放路径；旁证缺失或 audit_unavailable 时证据无效；只能按证据阶梯声明能力。
- 禁止：使用 Runtime 自己生成的成功报告作为唯一证据；把数据库增长或对话质量叫作涌现。

## 任务施工卡：P1 基础运行闭环

### P1-01 Event Store、实例租约和追加账本

- 输入：schemas/event.yaml、设计总图第 6、16.1、32.1 节。
- 实现文件：crates/cni-event-store、crates/cni-supervisor、schemas/identity.yaml、data/identity.json、data/supervisor-state.json、data/event-store.sqlite 的初始化迁移。
- 顺序：先取得唯一 Supervisor 启动锁并建立受保护的 supervisor-state；首次初始化只生成一次 identity.json 和 identity key，私钥进入 OS 受保护凭据区，计算 manifest/content hash；先建 SQLite WAL；实现单写者队列；实现 canonical serialization、payload_hash 和 prev_event_hash/event_hash 链；用同一 fencing token 写入唯一首事件 identity.created；实现 idempotency；实现每次启动新的 instance_id 和 lease_epoch；实现磁盘满、半写和写入失败停机；实现只读查询。
- 验收：runtime_id 在重启和恢复中不变，identity.created 只有一条且是首个领域事件；instance_id、lease_epoch、fencing_token 每次启动刷新；单元测试覆盖追加、重复键、旧 token、链头损坏、损坏 payload、事务回滚和重启；只有一个 writer；旧实例不能写入；失败不会提交半个事件。
- 禁止：实现目标调度；实现 Teacher；允许多个模块直接写 SQLite。

### P1-02 事件重放和 State Materializer

- 输入：P1-01、schemas/event.yaml。
- 实现文件：crates/cni-state、crates/cni-runtime 中的 reducer 入口。
- 顺序：定义每种事件的归约函数；建立 materialized view；绑定 last_seq 和 schema hash；实现从空状态重建；实现快照前后状态校验。
- 验收：在线物化状态和完整重放状态字节级一致；未知事件停止；物化视图删除后可重建；重复事件不改变状态。
- 禁止：直接写 current_state；在 reducer 中调用网络、Teacher 或随机逻辑。

### P1-03 L1/L2/L3 IR 验证器

- 输入：schemas/ir.yaml、P1-01。
- 实现文件：crates/cni-ir。
- 顺序：实现 Header 校验；实现 trust 和 taint 传播；实现 L2 到 L3 lowering；实现字段边界、单位、类型和资源合同校验；实现拒绝原因。
- 验收：合法样例通过；恶意文本、未知字段、越权字段、缺预算和低置信度事实被拒绝；所有拒绝有事件。
- 禁止：调用 WASM Executor；自动修补非法输入；把异常转换成默认值。

### P1-04 WASM Executor 和资源限制

- 输入：schemas/execution.yaml、P0-05、P1-03。
- 实现文件：crates/cni-executor。
- 顺序：固定 Wasmtime 版本和 hash；建立默认拒绝 imports；配置 fuel、内存、栈、表、输出和 deadline；实现 trap 分类；实现 usage 回执和进程健康检查。
- 验收：正常程序得到结果；死循环、越界、NaN、内存超限、输出超限和超时全部形成 execution.trapped；宿主进程继续可恢复。
- 禁止：允许 raw shell；允许 guest 自己打开网络、文件或进程；无限重试。

### P1-05 Fact Store 和 Skill Store

- 输入：schemas/event.yaml、schemas/ir.yaml、schemas/fact.yaml、schemas/skill.yaml。
- 实现文件：crates/cni-skill。
- 顺序：只引用唯一 schemas/fact.yaml；固定 Fact 的 fact_kind=ENTITY|RELATION|OBSERVATION|TRANSITION|CONSTRAINT 和 epistemic_state=UNKNOWN|HYPOTHESIS|ASSERTED|RETRACTED；实现唯一 ID、provenance、validity、ConflictSet 和 retraction；实现 Skill manifest、前置、后置、失败、资源和副作用合同；实现 active pointer。
- 验收：旧事实不被覆盖；冲突可查询；候选不能直接激活；active pointer 原子切换；回滚后查询结果确定。
- 禁止：再建 Memory Store、Knowledge Store 或第二个 Skill Registry。

### P1-06 Teacher Adapter 和候选记录

- 输入：P0-04、P0-05、P0-06。
- 实现文件：crates/cni-teacher。
- 顺序：定义 Teacher request、proposal、artifact hash 和模型指纹；限制上下文和秘密；记录 teacher_budget；把输出只写 Candidate。
- 验收：Teacher 超时、错误、污染和超预算可处理；Teacher 不能直接写 Fact、Skill、Goal 或 L3；回放不需要实时 Teacher。
- 禁止：把 Teacher 作为 root；把一次回答直接当作事实。

### P1-07 确定性程序编译和 cni-compiler verifier

- 输入：P0-05、P1-03、P1-04、P1-05、P1-06。
- 实现文件：crates/cni-compiler。
- 顺序：实现 Trace 分类；生成确定性程序；生成单元、属性、模糊、负例和 held-out 测试；生成 manifest 和依赖指纹；把 write_fact_candidate/propose_action 编译为受限返回值；执行 quarantine、shadow 和 canary。
- 验收：候选能被拒绝、隔离、验证和晋级；验证报告可追溯；candidate 只有经 cni-runtime/cni-compiler 重新校验后才能形成正式事件；guest 和 cni-executor 不能访问 EventWriter；候选失败不会修改 active pointer。
- 禁止：只用成功样本；把 exact reuse 当 Skill；让编译器修改权限或 IR。

### P1-08 JIT Graduation 闭环

- 输入：P1-05、P1-06、P1-07。
- 实现文件：crates/cni-runtime、crates/cni-skill、crates/cni-compiler 的唯一调用链。
- 顺序：实现 lookup miss；请求 Teacher；生成 Candidate；执行验证；晋级；执行；记录结果；第二次请求命中本地 Skill；硬禁 Teacher 隐式回调。
- 验收：参数、表达、单位变化和 held-out 输入仍成功；Teacher-free 运行记录为零；程序调用成本、旧能力和失败回滚有报告。
- 禁止：只测完全重复输入；让 Runtime 自己生成验收结论。

### P1-09 第一阶段 CNI-Bench 和独立评估

- 输入：P0-06、P1-08。
- 实现文件：crates/cni-bench、crates/cni-evaluator。
- 顺序：密封任务；启动独立 Evaluator；运行固定基线；采集系统调用、网络出口、Teacher、Neural、资源和结果；按 before/action/after 事件生成 independent_result 旁证；生成一次报告。
- 验收：B0、B1、B2 的条件分别明确；每项结果绑定 source_event_hashes、verifier_build_hash 和 status；旁证缺失、哈希不匹配或 audit_unavailable 时 evidence_invalid；报告能重放；Evaluator 与 Runtime 分离；失败样本和能力边界同时保存。
- 禁止：把一次绿色运行写成通用智能；不记录失败。

## 任务施工卡：P2 连续运行和 Adaptive State

### P2-01 Life Clock、Persistent Identity、Adaptive State 基础和事件触发

- 输入：P1-02、schemas/event.yaml、设计总图第 40 至 42 节。
- 实现文件：crates/cni-runtime、crates/cni-state、schemas/adaptive_state.yaml。
- 顺序：读取并校验 P1-01 创建的唯一 data/identity.json、identity.created 和事件链；实现 wall_time 与 life_time；禁止重新生成 runtime_id；实现 Adaptive State schema；由 cni-state 实现唯一纯 reducer，cni-runtime 只生成 clock/resource 事件；实现 bounded update functions；实现 adaptive_state.updated 事件；把状态归约接入 State Materializer。
- 验收：同一事件流得到相同状态；runtime_id 跨重启不变而 instance_id 每次变化；identity manifest hash 与 genesis 一致；所有变量在边界内；更新规则 hash 可追溯；状态不拥有权限；重复事件不重复累加。
- 禁止：创建 Bio Store；使用自然语言情绪作为底层状态；把 curiosity 变成不可关闭目标。

### P2-02 Goal、Commitment、循环记忆、Oscillator Bank 和有限调度

- 输入：P2-01、设计总图第 11、44 节。
- 实现文件：crates/cni-runtime、schemas/goal.yaml、schemas/adaptive_state.yaml。
- 顺序：实现 Goal 和 Commitment；实现 cyclic_memory item；实现 QUEUED 到 RESOLVED/EXPIRED 的状态机；实现 phase update；实现公平调度、最大尝试、过期和取消。
- 验收：未完成事项跨暂停保留；过期项退出；连续失败不会死循环；振荡器可重放；维护目标不会被探索目标饿死。
- 禁止：允许 Goal 改权限、取消急停或无限重试；把振荡器直接接到 WASM Executor。

### P2-03 Checkpoint、Pause、Suspend、Restore、fencing 和 Adaptive State 恢复

- 输入：P2-01、P2-02、P1-02、设计总图第 10、32、34 节。
- 实现文件：crates/cni-runtime、crates/cni-supervisor、checkpoints/ 结构。
- 顺序：绑定 event seq、event_chain_head_hash、runtime_id、schema hash、runtime build、WASM hash、primitive manifest、random seed、clock source 和 lease_epoch_at_snapshot；实现 pause、snapshot、restore；恢复时获取新的 instance_id、lease_epoch 和 fencing_token，不复用快照旧租约；实现未完成 intent 扫描和 reconcile。
- 验收：关机恢复状态一致；runtime_id 不变而新 instance_id/lease_epoch/fencing_token 生效；旧实例被 fencing；副作用 unknown 不重复；损坏快照停止；恢复后 Adaptive State、循环记忆和 active pointer 一致。
- 禁止：只恢复内存对象；忽略未完成外部动作；静默迁移未知 schema。

### P2-04 连续运行与 Adaptive State 基准

- 输入：P2-01、P2-02、P2-03。
- 实现文件：cni-bench 的 Life Bench 和 Adaptive State 报告。
- 顺序：运行固定事件序列；注入暂停、恢复、资源压力、重复无害事件、危险事件和未完成承诺；记录状态轨迹。
- 验收：Habituation、Sensitization、Oscillator、Cyclic Memory、Recovery 五类基准通过；状态轨迹可重放；无权限绕过。
- 禁止：用主观日志替代数值轨迹；以长期运行时间本身宣称生命。

## 任务施工卡：P3 结构抽象和迁移

### P3-01 Trace 归档和失败聚类

- 输入：P1-08、P2-04。
- 实现文件：crates/cni-compiler、benchmarks/trace 交付物。
- 顺序：按 request_id 收集 Trace；按输入、输出、失败、资源和前置条件分组；保存负例和 Unknown；生成可审计聚类报告。
- 验收：每个聚类能回到事件；错误原因不被成功率覆盖；归档不会修改生产状态。
- 禁止：把相似文本直接视为相同程序；丢弃失败 Trace。

### P3-02 Skill 组合候选生成

- 输入：P3-01、P1-05。
- 实现文件：crates/cni-compiler。
- 顺序：匹配 Skill 的类型、前置和后置；生成组合候选；计算资源和副作用合同；拒绝循环依赖和不满足前置的组合。
- 验收：组合候选有唯一 manifest；每一步可追溯；失败组合隔离；不会绕过验证器。
- 禁止：只按名称拼接；隐式添加权限或环境能力。

### P3-03 MDL 候选、Expression Tag 和 held-out 抽象验证

- 输入：P3-02、P0-06、设计总图第 45 节。
- 实现文件：crates/cni-compiler、crates/cni-skill。
- 顺序：计算候选描述长度；提出 Expression Tag；生成 inherited_from；执行 held-out、负例、资源和回滚测试；通过后再进入 shadow/canary。
- 验收：压缩收益、未见任务收益和未来行为变化同时成立；Tag 可沉默、恢复和回滚；无 Tag 直接激活。
- 禁止：只因数据库变大称为抽象；把 Tag 写进 cni-neural 权重。

### P3-04 结构性学习基准

- 输入：P3-03。
- 实现文件：cni-bench、cni-evaluator。
- 顺序：密封原语和新组合任务；禁止完整答案；运行多随机种子；记录新增程序、抽象、迁移、失败和人工介入。
- 验收：B3 条件满足；Evaluator 可确认没有答案泄漏；结果能从事件重放。
- 禁止：只测试设计者手写的组合；只报告成功案例。

## 任务施工卡：P4 环境和外部记忆

### P4-01 Environment Adapter 与 Stigmergy Manager 合同

- 输入：P2-04、设计总图第 12、46 节。
- 实现文件：crates/cni-world、schemas/environment_mark.yaml。
- 顺序：定义 observe、available_actions、act、snapshot、restore、validate_state；定义 MarkProposal、TTL、typed payload、权限、冲突、清理和 reconciliation。
- 验收：外部痕迹不成为 Event Store 替代；标记有 provenance、hash、过期和 owner；外部文本不能直接成为 L3。
- 禁止：直接接 方块世界游戏；允许无限写标记；把环境状态当永久真相。

### P4-02 确定性模拟环境

- 输入：P4-01。
- 实现文件：environments/synthetic、crates/cni-world。
- 顺序：实现有限状态、动作空间、扰动、快照和恢复；实现资源、风险、延迟和回执；固定随机种子。
- 验收：相同种子和事件流得到相同结果；故障注入可触发；环境快照可恢复。
- 禁止：引入开放网络或未记录随机源。

### P4-03 方块世界游戏 结构化接口与环境标记

- 输入：P4-01、P4-02。
- 实现文件：environments/方块世界游戏、crates/cni-world。
- 顺序：先实现结构化 observe；再实现动作回执；接入标记创建、观察、过期和清理；保存环境快照引用。
- 验收：状态、动作、回执和标记事件可追溯；权限、数量和 TTL 有效；游戏断开不会损坏 Runtime。
- 禁止：接入纯屏幕键鼠；让游戏文本直接进入 L3。

### P4-04 环境适应、故障注入和 Stigmergy 基准

- 输入：P4-03。
- 实现文件：cni-bench、cni-evaluator。
- 顺序：注入环境变化、标记冲突、标记过期、断线、动作失败和恢复；测技能迁移和外部记忆使用。
- 验收：B4 前置条件可测；标记污染不会扩大权限；失败后能恢复或明确停止。
- 禁止：只凭游戏时长宣称具身智能。

## 任务施工卡：P5 神经能力和慢速核心更新

### P5-01 冻结 Neural Runtime 边界

- 输入：P3-04、P4-04、设计总图第 16.2、32.2 节。
- 实现文件：python/cni-neural 的 IPC 合同和模型指纹合同。
- 顺序：定义消息 schema、输入输出 hash、模型指纹、deadline、队列、背压、错误和 fallback；定义 Teacher-free 禁止项。
- 验收：神经进程不能写 Event Store、cni-policy、Skill active pointer 或 WASM Executor；崩溃可降级；所有调用有事件。
- 禁止：共享可变内存；隐式网络；神经进程直接发外部动作。

### P5-02 Neural Skill 隔离、Expression Tag 和降级

- 输入：P5-01、P3-03。
- 实现文件：python/cni-neural、crates/cni-skill。
- 顺序：实现 Neural Skill manifest；限制 active 数量和 VRAM；接入 Expression Tag；实现 fallback、shadow、canary 和 rollback。
- 验收：超出预算拒绝加载；门控只能改变排序；神经失败走已定义 fallback；新旧 Skill 结果可审计。
- 禁止：让 Neural Skill 成为隐藏 Teacher；在线修改 cni-neural。

### P5-03 Neural Candidate 离线晋级

- 输入：P5-01、P5-02。
- 实现文件：python/cni-neural、cni-evaluator 交付物。
- 顺序：建立 cni-neural candidate；冻结训练数据和依赖；执行历史回归、新任务、资源、污染和安全检查；生成晋级报告；人工或规则门槛批准。
- 验收：候选只能离线运行；旧能力达到保留阈值；权限和 Supervisor 不可变；active pointer 原子切换。
- 禁止：运行体在线自改核心；只报告新任务增长。

### P5-04 持续学习和遗忘基准

- 输入：P5-02、P5-03。
- 实现文件：cni-bench、cni-evaluator。
- 顺序：固定旧技能集；加入新技能集；进行 Teacher-free、重启、清缓存和资源受限运行；记录旧能力、新能力、迁移和成本。
- 验收：B2、B3、B5 的门槛分别报告；遗忘、资源和人工介入都可审计。
- 禁止：把新参数数量或记忆条数当成长进步。

## 任务施工卡：P6 多模态和跨身体

### P6-01 多模态到 L0 的适配合同

- 输入：P5-04、schemas/ir.yaml。
- 实现文件：crates/cni-world、schemas/ir.yaml 的 L0 扩展。
- 顺序：定义图像、声音、视频和身体传感器的来源、时间、对象引用、残差和 hash；规定 unknown、taint 和丢帧。
- 验收：所有模态可以引用同一世界对象；输入可回放；不能直接触发 L3。
- 禁止：把所有模态强行合并为无来源 token。

### P6-02 视觉适配器

- 输入：P6-01。
- 实现文件：crates/cni-world 的视觉适配器。
- 顺序：接收图像；生成 L0；保存来源和残差；处理分辨率、丢帧和资源上限；交给统一 IR 验证。
- 验收：资源超限拒绝；对象来源可追溯；输出不能绕过 L1/L2。
- 禁止：视觉模型直接调用 WASM Executor。

### P6-03 声音和连续视频适配器

- 输入：P6-01、P6-02。
- 实现文件：crates/cni-world 的音视频适配器。
- 顺序：定义时间窗口、帧序、丢失、延迟和压缩；生成 L0 事件；保持对象引用和 provenance。
- 验收：连续输入可分段回放；丢帧不会伪造事实；资源预算有效。
- 禁止：无界缓存媒体。

### P6-04 跨身体适配合同

- 输入：P6-01。
- 实现文件：crates/cni-world、schemas/environment_mark.yaml。
- 顺序：定义身体能力、限制、校准、健康和动作回执；把高层 Skill 映射到身体适配器；把实时安全控制留在外部控制器。
- 验收：身体变化不破坏 runtime_id、Event Store、Skill 历史和权限；不可达动作被拒绝。
- 禁止：让 CNI-X 直接控制 100Hz 以上的电机闭环。

### P6-05 最终系统验收

- 输入：P6-02、P6-03、P6-04 以及全部历史报告。
- 实现文件：cni-evaluator 的最终报告。
- 顺序：逐道检查 G0-G4；执行 B0-B6 能力阶梯；检查工作区、Git、依赖、权限、资源、恢复和失败报告；写最终能力与非能力声明。
- 验收：只有项目表所有任务 DONE、所有闸门有证据、主线绿色提交且没有未解释失败时才算完成。
- 禁止：用演示视频、主观感觉或单次成功替代验收。

## 短上下文施工包

本节是本项目表中任务卡的执行细化，不是第二份进度表。它不保存任务状态；状态、顺序和 WIP 只看本文件顶部的验收状态表。上下文有限的执行模型每次只读取：本节对应的一行、上面的同 ID 任务卡、设计总图列出的对应标题和当前 Git diff。

### 统一施工前置

1. 工作目录和唯一 Git 仓库固定为 D:\智能涌现；实现路径相对该根目录解析。
2. 设计阶段任务只修改本文件和 CNI-X-设计总图.md；实现阶段只修改本任务列出的路径。
3. Rust 使用仓库锁定的 stable toolchain；依赖版本只写 Cargo.lock，由 Git 管理，不在目录名中带版本。
4. 所有公共 Rust API 返回 Result<T, ErrorCode>；错误码使用大写 snake case，错误必须写到事件或验证报告。
5. SQLite 只允许 cni-event-store 的 EventWriter 写入；测试可以创建临时数据库，但不能让业务模块直接取得写连接。
6. 每项任务只运行本卡列出的验证一次。验证不过回到源头合同修复；验证通过后停止。

### P0 设计合同的精确落点

| ID | 先读的设计标题 | 唯一修改范围 | 必须落地的合同/API | 唯一验证 |
|---|---|---|---|---|
| P0-01 | 第 1、2、15、16 节 | 三个根文档和 Git 元数据 | 项目名 CNI-X、唯一 Runtime、唯一 Event Store、唯一进度文件 | git log -1 --oneline 退出码 0，三个文档存在 |
| P0-02 | 第 1、3、5、6、7、9、9.1、16、17、20、21、23、26、39 至 56 节 | CNI-X-设计总图.md、CNI-X-项目表.md | 每个对象的 owner、输入、输出、禁止职责；Event Store 哈希链、唯一身份、cni-policy 三阶段、Adaptive State、Program DSL、独立结果旁证、主动实验、Stigmergy、外部项目审计和研究边界 | PowerShell 结构检查脚本：标题唯一、旧字段无命中、任务 ID 顺序不变、关键边界词齐全，退出码 0 |
| P0-03 | 第 6、17.1、18、20、34 节 | schemas/event.yaml | EventRequest {event_id,event_type,runtime_id,instance_id,wall_time,life_time,source_type,source_id,causation_id,correlation_id,idempotency_key,fencing_token,payload,payload_hash,schema_version,importance,confidence,created_at}；EventRecord {seq,prev_event_hash,event_hash}；append/read/replay；canonical JSON | schema 合法/非法样例一次校验，退出码 0 |
| P0-04 | 第 5、17.2、21、27.5 节 | schemas/ir.yaml | IRHeader、L0/L1/L2/L3、字段级 taint、parse_input/validate/lower/validate_l3 | 合法样例和五类拒绝样例一次校验，退出码 0 |
| P0-05 | 第 9、9.1、17.4、20、21、49 节 | schemas/capability.yaml、schemas/execution.yaml | CapabilityToken、ResourceBudget、cni-policy V0/V1/V2、ExecutionRequest/Result、execution.requested durable outbox、imports allowlist、unknown receipt、rollback pointer | 无 token、无预算、raw shell、未声明 import、guest 直接写 Event Store、unknown 自动重试六种样例一次拒绝 |
| P0-06 | 第 14、23、29、30、31、32、56 节 | cni-bench 和 cni-evaluator 合同文件 | B0-B6、Teacher 配置、sealed task、audit_unavailable、request_id 报告字段、independent_result 旁证和外部机制登记 | 固定报告 schema、旁证哈希和污染样例一次校验 |

### P1 基础闭环的精确落点

| ID | 唯一修改范围 | 必须实现的函数或结构 | 边界和失败码 | 唯一验证 |
|---|---|---|---|---|
| P1-01 | crates/cni-event-store、crates/cni-supervisor、schemas/identity.yaml、data/identity.json、data/supervisor-state.json、迁移文件 | StartupLock::acquire、IdentityManifest::load_or_initialize、EventWriter::append、read、verify_hash、verify_chain；Lease::acquire/renew/validate；WAL 初始化 | identity 重复或 genesis 不一致为 IDENTITY_CONFLICT；DUPLICATE_IDEMPOTENCY 返回旧 receipt；payload hash 冲突为 IDEMPOTENCY_CONFLICT；prev_event_hash 或 event_hash 不匹配为 CHAIN_CORRUPT；旧 token 为 FENCED；事务失败为 STORE_UNAVAILABLE | 一个临时 WAL 数据库执行首次身份绑定、追加、重复、链头校验、旧 token、重启恢复和磁盘错误样例 |
| P1-02 | crates/cni-state、runtime reducer 入口 | Reducer::apply(event)、Materializer::rebuild(from_seq)、StateHash；Adaptive State 纯 reducer | 未知事件 UNKNOWN_EVENT 停止；重复 seq 不重复归约；在线和重放 hash 不同为 STATE_DIVERGENCE | 删除 materialized view 后从 seq=0 重建并比较 canonical state hash |
| P1-03 | crates/cni-ir | validate_header、propagate_taint、lower_l2、validate_l3 | 未知 schema SCHEMA_UNKNOWN；控制 taint CONTROL_TAINT；单位/范围错误 FIELD_INVALID；不自动填默认值 | 合法 L0-L3、外部指令、未知字段、低置信 Fact、缺预算样例一次运行 |
| P1-04 | crates/cni-executor | cni-executor::prepare、execute、watchdog、classify_trap | 只接受 DSL 编译 artifact；fuel/CPU/内存/栈/输出/deadline 任一超限分别返回 BUDGET_EXHAUSTED；checked arithmetic trap；host 超时 HOST_TIMEOUT | 正常程序、死循环、checked overflow、NaN、超时、输出超限各运行一次 |
| P1-05 | crates/cni-skill、schemas/fact.yaml、schemas/skill.yaml | FactStore::record/retract/conflicts；SkillStore::lookup/record/promote/rollback；唯一 active pointer | Fact schema 只能来自 schemas/fact.yaml；重复 ID DUPLICATE_ID；无 provenance PROVENANCE_MISSING；未验证候选 NOT_VERIFIED；指针切换原子 | fact 冲突、候选隔离、promote、rollback、重启查询一次 |
| P1-06 | crates/cni-teacher | TeacherAdapter::request、record_proposal、disable；Candidate 引用 artifact hash | 超时 TEACHER_TIMEOUT；预算 TEACHER_BUDGET；污染 TEACHER_CONTAMINATION；Teacher 不能取 EventWriter | Teacher 正常、错误、超时、Teacher-free IPC 禁用各一次 |
| P1-07 | crates/cni-compiler、schemas/skill.yaml | DSL AST、canonical hash、类型/效果检查、checked Wasm lowering、static cost、负例生成、candidate 返回 ABI | 深度/循环/调用图/成本违规分别拒绝；body hash 相同才去重；未声明 Wasm PROGRAM_MANIFEST_MISSING；guest EventWriter 写入 GUEST_STORE_ACCESS | 一个算术 Program 的 canonical hash、candidate ABI、负例、held-out manifest 和 trap 分类一次 |
| P1-08 | runtime/compiler/skill 唯一调用链 | lookup -> request_teacher? -> record_candidate -> verify -> promote -> execute；candidate 只能经 Runtime/EventWriter 落正式事件；Teacher-free 配置开关 | 第二次相同泛化请求必须命中本地 Skill；Teacher 调用为 0；验证失败不改 active pointer；guest 不能直写事实、目标或执行事件 | 首次 miss 和第二次参数/表达变化请求各一次，检查事件顺序 |
| P1-09 | crates/cni-bench、crates/cni-evaluator | sealed task loader、baseline runner、independent_result sidecar、独立 report writer | Evaluator 不能写生产 DB；网络/Teacher/audit 不可用或 source hash 不匹配写 evidence_invalid | B0-B2 固定任务、旁证和失败样本报告一次 |

### P2 连续运行的精确落点

| ID | 唯一修改范围 | 必须实现的函数或结构 | 边界和失败码 | 唯一验证 |
|---|---|---|---|---|
| P2-01 | crates/cni-state、crates/cni-runtime、schemas/adaptive_state.yaml | LifeClock、读取 P1-01 的 runtime_id/instance_id；AdaptiveReducer::apply；参数 hash；adaptive_state.updated | runtime_id 只来自 P1-01 identity.json；instance_id/lease_epoch/fencing_token 由 Supervisor 每次启动刷新；所有连续量 clip 到 [0,1]；重复 event_id 不重复累加；参数 hash 不匹配 PARAMETER_MISMATCH；状态无权限字段 | 固定 event 序列重放两次比较状态 hash，检查身份绑定和 0/1 边界 |
| P2-02 | crates/cni-runtime、schemas/goal.yaml、schemas/adaptive_state.yaml | Goal 状态机、goal.attempted/goal.resolved/goal.expired、四队列公平调度、cycle_item 引用、life_clock.advanced、resource.usage_recorded、oscillator.advanced | 过期 GOAL_EXPIRED；尝试超限 ATTEMPT_LIMIT；无合法实验 WAITING_EVIDENCE；维护队列至少获机会 | 未完成 Goal 暂停/恢复、三次失败、四振荡器相位和公平窗口一次 |
| P2-03 | runtime/supervisor/checkpoints | snapshot manifest、event_chain_head_hash、pause/checkpoint/restore、reconciliation.required/completed、reconcile 未完成 intent、fresh instance_id/lease_epoch/fencing_token | schema/build/dependency/chain 不匹配 RESTORE_INCOMPATIBLE；旧 token FENCED；unknown 副作用 RECONCILIATION_REQUIRED；快照损坏 SNAPSHOT_CORRUPT；旧租约不得复用 | 关机恢复、新旧实例并发写、损坏快照和 unknown receipt 各一次 |
| P2-04 | cni-bench Life Bench 及报告 | 固定事件序列、资源压力、无害重复、危险刺激、未完成承诺注入 | 报告必须含数值轨迹、事件 refs、seed、parameter hash；不以运行时长作生命证据 | 五类 Adaptive State 基准合并运行一次 |

### P3 抽象和迁移的精确落点

| ID | 唯一修改范围 | 必须实现的函数或结构 | 边界和失败码 | 唯一验证 |
|---|---|---|---|---|
| P3-01 | compiler trace 归档和 benchmarks/trace | TraceStore::append/query、按输入/输出/失败/资源聚类 | 每个 cluster 回到 event refs；Unknown 和负例不可丢；生产状态只读 | 固定成功、失败、Unknown trace 聚类一次 |
| P3-02 | crates/cni-compiler | 前置/后置类型匹配、组合 AST、effect/cost 合并、循环依赖检测 | 前置不满足 PRECONDITION_MISSING；循环 COMPOSITION_CYCLE；不加权限 | 两个 primitive 的合法和非法组合各生成一次 |
| P3-03 | compiler/skill | subtree normalize、typed holes、MDL、Expression Tag mode、shadow/canary | net_gain<=0 隔离；held-out<0.80 或旧回归>0.05 不晋级；Tag 不改权限 | 两家族三 held-out 任务一次抽象晋级/拒绝 |
| P3-04 | cni-bench、cni-evaluator | sealed primitive family、无完整答案的新组合、多 seed 报告 | 答案泄漏或人工介入 evidence_invalid；只报成功 REPORT_INCOMPLETE | B3 报告一次 |

### P4 环境和外部记忆的精确落点

| ID | 唯一修改范围 | 必须实现的函数或结构 | 边界和失败码 | 唯一验证 |
|---|---|---|---|---|
| P4-01 | crates/cni-world、schemas/environment_mark.yaml | EnvironmentAdapter::{observe,available_actions,act,snapshot,restore,validate_state}；Stigmergy propose/activate/expire/reconcile | mark 数量/大小/TTL 超限；UNTRUSTED_CONTROL 不能写；冲突进入 ConflictSet | schema、TTL、冲突、idempotency、receipt 样例一次 |
| P4-02 | environments/synthetic、cni-world | 固定 seed 的有限状态环境、动作空间、扰动、snapshot/restore、binary outcomes | 未声明随机源 RANDOM_SOURCE_MISSING；状态 hash 不一致 ENV_DIVERGENCE | 相同 seed/event stream 两次状态 hash 相同，并注入一次故障 |
| P4-03 | environments/方块世界游戏、cni-world | 结构化 observe/action receipt；标记映射；断线状态 | 不接纯屏幕键鼠；断线 WORLD_DISCONNECTED；游戏文本默认 UNTRUSTED_DATA | 连接、动作、标记创建/观察/过期/断线一次 |
| P4-04 | cni-bench、cni-evaluator | 环境变化、标记污染/冲突/过期、动作失败、恢复报告 | 标记不得扩大权限；没有 receipt 不确认成功 | World/Life/Mark 组合报告一次 |

### P5 神经能力的精确落点

| ID | 唯一修改范围 | 必须实现的函数或结构 | 边界和失败码 | 唯一验证 |
|---|---|---|---|---|
| P5-01 | python/cni-neural IPC 合同 | request/response schema、input hash、model fingerprint、deadline、queue/backpressure、fallback | Neural 进程无 EventWriter/cni-policy/WASM Executor 权限；崩溃 NEURAL_UNAVAILABLE；Teacher-free 不得偷偷启用 | 正常、超时、崩溃、队列满各一次 |
| P5-02 | python/cni-neural、cni-skill | Neural Skill manifest、VRAM/active 上限、Expression Tag、shadow/canary/rollback | 超预算 NEURAL_BUDGET；Tag 只能排序；失败走 verified fallback | 新旧 Skill 对照、门控抑制、回滚一次 |
| P5-03 | python/cni-neural、cni-evaluator | 离线 cni-neural candidate、冻结数据/依赖、历史回归、污染和安全报告 | 在线写 cni-neural ONLINE_NEURAL_WRITE；旧能力回归超阈值不晋级 | 候选晋级和拒绝各一次 |
| P5-04 | cni-bench、cni-evaluator | 旧技能集/新技能集、清缓存、重启、Teacher-free、资源报告 | 只增加参数/记录不算增长；遗忘和人工介入必须报告 | B2/B3/B5 固定运行一次 |

### P6 多模态和跨身体的精确落点

| ID | 唯一修改范围 | 必须实现的函数或结构 | 边界和失败码 | 唯一验证 |
|---|---|---|---|---|
| P6-01 | cni-world、schemas/ir.yaml | L0 adapter header、timestamp、source_ref、object_ref、residual、frame hash、drop policy | 丢帧 FRAME_LOST；不能直接生成 L3；来源缺失 PROVENANCE_MISSING | 图像/声音/视频/身体传感器 L0 样例一次 |
| P6-02 | cni-world vision adapter | 输入限额、对象引用、残差、L0 输出、统一 IR validate | 资源超限 VISION_BUDGET；不能调用 WASM Executor | 正常、超分辨率、丢帧和来源追踪一次 |
| P6-03 | cni-world audio/video adapter | 时间窗、帧序、压缩、延迟、无界缓存拒绝 | 缓存超限 MEDIA_BUDGET；丢帧不得伪造事实 | 连续片段分段回放一次 |
| P6-04 | cni-world、schemas/environment_mark.yaml | 身体能力/限制/校准/健康/回执；高层 Skill 映射 | 不可达 ACTION_UNREACHABLE；CNI-X 不做 100Hz 电机闭环 | 身体替换后 runtime_id、历史和权限一致 |
| P6-05 | cni-evaluator 最终报告 | G0-G4、B0-B6、依赖/权限/资源/恢复/失败报告检查 | 任一未完成任务、未解释失败或审计不可用都不通过 | 只运行一次最终验收命令 |

### 短上下文模型的交付格式

每个任务完成时，执行模型只在项目表当前行填写：状态、唯一交付物路径、一次验证命令、退出码和 Git commit。禁止粘贴完整日志；失败只保留首个源头错误和修复后的退出码。下一个任务开始前先读取新的当前行和新的 commit，不从上一任务的聊天记忆推断文件状态。

=== END FILE ===

=== FILE: CNI-X-设计总图.md ===
# CNI-X 设计总图

## 1. 设计身份与唯一命名

- 项目唯一名称：CNI-X
- 运行体唯一名称：CNI Runtime
- 事件账本唯一名称：Event Store
- 结构化中间表示唯一名称：CNI IR
- 能力对象唯一名称：Skill
- 外部提议来源统一称为：Teacher
- 受控执行环境统一称为：WASM Executor
- 持久主体身份统一称为：runtime_id
- 每次进程启动的实例身份统一称为：instance_id
- 租约代次统一称为：lease_epoch；写入凭据统一称为：fencing_token
- 任务进度唯一来源：CNI-X-项目表.md
- 版本唯一来源：Git 提交、分支和标签

项目内禁止把同一对象再命名为第二个名称。Digital Organism 只作为研究目标的描述，不作为项目、运行体、目录或代码对象名称。

代码文件、模块、服务和能力对象不得带版本后缀。版本变化由 Git 管理，变更必须直接修改唯一实现。

旧讨论中的名称统一映射如下，右侧是唯一正式名称：

| 讨论名称 | 正式名称 | 说明 |
|---|---|---|
| CNI-OS | CNI Runtime 控制平面 | 不建立第二个 OS 实现 |
| CNI-Life | CNI Runtime 的生命周期能力 | 不建立第二个 Life Runtime |
| World Runtime | cni-world | 环境适配器和环境快照 |
| CNI-Bio Layer | Adaptive State Layer | cni-state 内的可审计状态归约 |
| Consolidation | cni-runtime 的 Consolidation 流程 | 不是独立数据库或第二个运行时 |
| Stigmergy | Stigmergy Manager | 唯一环境痕迹管理器 |

## 2. 目标与边界

CNI-X 是一个以计算机原生能力为基础的持续运行系统。它把状态、事件、程序、搜索、验证、资源调度、快照、恢复和受控结构演化作为智能的主要载体。神经网络可以作为可替换的提议、感知或残差计算组件，但不是系统本体。

系统最终要具备以下性质：

1. 持久身份：系统能够跨暂停、关机和恢复保持可追溯的连续历史。
2. 事件驱动：用户、环境、计时器和资源变化都可以触发有限权限内的行动。
3. 资源受限：每个行动拥有 CPU、GPU、内存、磁盘、网络和截止时间预算。
4. 可执行：系统能够把目标转成经过验证的结构化执行调用。
5. 可学习：经验能够转成事实、规则、图、程序或技能，并改变未来的计算路径。
6. 可维护：系统能够检测错误、恢复状态、回滚候选更新并继续运行。
7. 可审计：所有重大状态变化、外部行动和能力晋级都有来源和证据链。
8. 可扩展：知识、技能、环境和身体可以增长，但活动工作集受固定预算约束。

本设计不对意识、主观体验或生物意义上的生命作出结论。数字生命是一个工程操作定义。

## 3. 系统边界

系统内部：

- cni-supervisor；
- CNI Runtime；
- Event Store；
- CNI IR；
- State Materializer；
- Adaptive State Layer；
- Fact Store；
- Skill Store；
- Scheduler；
- cni-policy；
- WASM Executor；
- cni-compiler verifier；
- Checkpoint and Recovery；
- Teacher Adapter；
- Stigmergy Manager；
- cni-evaluator；
- 后续的 cni-world 和 cni-neural 通过 CNI Runtime 的接口接入；生命周期能力归 CNI Runtime 所有。

系统外部：

- 用户；
- 文件、网络、游戏、模拟器和设备；
- Teacher 来源；
- 操作系统；
- 外部模型或外部服务。

任何外部输入默认属于不可信数据。数据可信度与控制可信度分开记录：未经验证的外部值可以作为候选数据进入声明为“数据槽位”的字段，但不能进入控制字段、权限字段、Skill 选择字段或 L3 操作类型。任何外部行动必须经过结构化意图、验证、权限和执行器。

## 4. 总体架构

~~~mermaid
flowchart TD
    WORLD[外部世界<br/>用户 文件 网络 游戏 设备]
    INPUT[输入适配器]
    SUP[Supervisor<br/>租约 fencing 急停]
    RUNTIME[CNI Runtime<br/>命令与调度]
    EVAL[独立 Evaluator<br/>只读审计]
    EVENT[Event Store<br/>单写者追加账本]
    IR0[CNI IR<br/>L0 感知]
    IR1[CNI IR<br/>L1 语义]
    IR2[CNI IR<br/>L2 认知]
    IR3[CNI IR<br/>L3 执行]
    STATE[State Materializer<br/>状态与索引]
    ADAPT[Adaptive State Layer<br/>习惯化 振荡 Expression Tag]
    STIG[Stigmergy Manager<br/>环境标记]
    SCHED[Scheduler<br/>目标与预算]
    ROUTER[Compute Controller<br/>选择计算器]
    STORE[Fact Store 与 Skill Store]
    TEACHER[Teacher Adapter]
    COMPILER[cni-compiler<br/>候选生成与晋级]
    VERIFY[cni-compiler verifier]
    PERM[cni-policy]
    EXEC[WASM Executor]
    RESULT[结果与副作用]
    CHECK[Checkpoint and Recovery]

    WORLD --> INPUT
    WORLD --> STIG
    STIG --> INPUT
    INPUT --> RUNTIME
    SUP --> RUNTIME
    RUNTIME --> EVENT
    EVENT --> IR0
    IR0 --> IR1
    IR1 --> STATE
    STATE --> IR2
    STATE --> ADAPT
    ADAPT --> SCHED
    IR2 --> SCHED
    SCHED --> ROUTER
    ROUTER --> STORE
    ROUTER --> TEACHER
    ROUTER --> COMPILER
    STORE --> IR3
    TEACHER --> COMPILER
    COMPILER --> VERIFY
    VERIFY --> IR3
    IR3 --> PERM
    PERM --> EXEC
    EXEC --> RESULT
    RESULT --> EVENT
    EVENT --> CHECK
    CHECK --> STATE
    EVAL -.-> EVENT
    EVAL -.-> SUP
~~~

系统不是一次调用后结束，而是持续经过：

~~~mermaid
stateDiagram-v2
    [*] --> BOOT
    BOOT --> RESTORE
    RESTORE --> IDLE
    IDLE --> INTERACT: 用户事件
    IDLE --> EXECUTE: 环境事件或已批准目标
    IDLE --> MAINTAIN: 资源或健康事件
    INTERACT --> EXECUTE
    EXECUTE --> OBSERVE_RESULT
    OBSERVE_RESULT --> LEARN
    LEARN --> VERIFY_UPDATE
    VERIFY_UPDATE --> IDLE
    MAINTAIN --> CHECKPOINT
    CHECKPOINT --> IDLE
    IDLE --> SUSPEND: 无工作或资源策略
    SUSPEND --> RESTORE: 新事件
    IDLE --> SHUTDOWN: 管理员停止
    CHECKPOINT --> SHUTDOWN: 管理员停止
~~~

## 5. CNI IR

所有 IR 共享同一个头部：

~~~text
ir_id
ir_level
ir_type
schema_namespace
schema_version
created_at
created_by
confidence
provenance
validity
security
taint
evidence_refs
payload
~~~

四级 IR 的职责固定：

| 层级 | 名称 | 职责 | 不允许承担的职责 |
|---|---|---|---|
| L0 | Perception | 表示原始感知、观测、残差和来源 | 不直接生成行动 |
| L1 | Semantic | 表示实体、事实、关系、规则、事件和不确定性 | 不直接执行程序 |
| L2 | Cognitive | 表示目标、计划、假设、预算、风险和承诺 | 不绕过验证器产生宿主调用 |
| L3 | Execution | 表示经过结构化的执行器、参数、能力和限额 | 不接受 raw shell、未经授权的控制值或未声明的数据槽位 |

L0 必须允许符号字段、稀疏特征和连续残差同时存在。不能假设所有感知都已经被符号化。

假设不能直接晋级为事实。事实、规则、技能和 IR 扩展都必须携带来源、版本、验证结果和回滚指针。

taint 只有四个值：

~~~text
UNTRUSTED_CONTROL   外部文字、模型输出或未解析标记；禁止进入控制字段
UNTRUSTED_DATA      可观察数据；只能进入声明的 data slot
VALIDATED_DATA      通过 schema、范围、来源和冲突检查的数据槽位
TRUSTED_AUTHORITY   Supervisor、人工批准或已验证内部事件
~~~

taint 传播是字段级的。字符串不会因为“看起来像指令”而变成控制；相反，任何写入 executor、capability_token、skill_ref、executor 类型或环境动作类型的字段都必须是 TRUSTED_AUTHORITY 或由固定规则从 VALIDATED_DATA 派生。外部数值经过单位、范围、时间和来源校验后可以作为程序参数，但仍不能改变程序结构、权限、预算或停止条件。验证器拒绝无法证明字段来源的 L3。

## 6. Event Store 与状态

Event Store 是唯一历史真相。所有重大状态变化必须先形成事件，再由 State Materializer 生成当前状态。

runtime_id 是跨暂停、重启和恢复不变的主体身份，保存在唯一 identity manifest 中；instance_id 是每次 Supervisor 启动时新建的进程代次，不能代替主体身份。事件最低字段（由 Event Store 形成最终 EventRecord）：

~~~text
seq
event_id
event_type
runtime_id
instance_id
wall_time
life_time
source_type
source_id
causation_id
correlation_id
idempotency_key
fencing_token
payload
payload_hash
prev_event_hash
event_hash
schema_version
importance
confidence
created_at
~~~

约束：

- SQLite WAL 作为在线事件账本；
- 只有一个 EventWriter 写入；
- 其他模块通过队列提交事件；
- event_id 使用全局唯一的 ID；时间排序只由 seq 和 wall_time 提供；
- seq 用于重放和快照边界；
- prev_event_hash 是前一条 EventRecord 的 event_hash；第一条 identity.created 使用固定的 EVENT_CHAIN_GENESIS_HASH = SHA-256(UTF-8("CNI-X:event-chain:genesis"))；
- event_hash = SHA-256(canonical(EventRecord 中除 event_hash 外的全部字段))，canonical 编码固定为 UTF-8、按 key 排序、UTC RFC3339 时间、有限浮点和十进制整数；
- EventRequest 不得携带 seq、prev_event_hash 或 event_hash；唯一 EventWriter 在同一 SQLite 事务内读取链头、计算两个哈希并写入；verify_hash 必须同时验证 payload_hash、event_hash 和整条 prev_event_hash 链；
- 物化索引和缓存可以删除并重建；
- 大型媒体、模型和快照进入内容寻址 Blob Store；Blob 以 SHA-256 作为唯一地址，只能原子创建和 fsync，写入后必须校验大小与哈希，禁止覆盖；Event 只保存 blob_ref 和哈希，引用缺失或不匹配时停止恢复；垃圾回收只能删除没有任何 Event/Checkpoint 引用且已完成审计的 Blob。
- Parquet 只能作为导出和归档格式；
- 任何重放失败必须停止恢复并报告，不得静默跳过。

wall_time 表示现实时间，life_time 表示运行体实际活跃的逻辑时间。关机期间 wall_time 可以推进，life_time 不自动推进。

持久身份只有一个来源：身份的唯一 schema 是 schemas/identity.yaml；首次初始化在 Supervisor 的初始化租约内写入不可变的 data/identity.json，并追加唯一的 identity.created 事件绑定其 content_hash。identity.json 至少包含 runtime_id、created_at、identity_public_key 和 manifest_hash；identity_public_key 在首次初始化时生成并固定，私钥只存于 Supervisor 使用的操作系统受保护凭据区，不进入 Event Store、Runtime 或 guest；manifest_hash 是除自身字段外 canonical manifest 的 SHA-256。若文件已存在但 genesis 事件尚未提交，只能用同一 manifest_hash 重试绑定，不能替换文件或生成第二个 runtime_id；写入失败时 Runtime 不得启动。后续启动只读校验该文件、identity.created 和事件链。instance_id 在每次启动事件中绑定本次进程，并作为该进程所写每条事件的头部字段；重启必须生成新的 instance_id。

schemas/identity.yaml 的唯一字段合同为：

~~~yaml
identity:
  schema: identity
  runtime_id: uuid
  created_at: timestamp
  identity_public_key: pem_or_der
  manifest_hash: sha256
~~~

manifest_hash 计算时排除 manifest_hash 字段本身；identity.created 的 payload 必须同时记录 runtime_id、manifest_hash 和 identity.json 的 content_hash。

## 7. 记忆与能力

本系统只保留五类正式对象：

1. Event：原始历史，不可覆盖。
2. Fact：带来源、有效期和冲突集合的语义事实。
3. Skill：带前置条件、后置条件、实现、测试和版本指针的可复用能力。
4. Goal：带预算、优先级、所有者、状态和成功测试的任务承诺。
5. Self State：身份、当前模式、当前目标、能力、未知、资源、权限和承诺。

Working State、Adaptive State 和检索结果都是 Self State 的有界物化视图，不是新的持久对象或第二个数据库；删除视图后必须从 Event Store 重建。

Candidate、TeacherProposal、VerificationReport、MarkProposal 和 ExecutionResult 是候选工件、事件载荷或证据附件，不是第六种持久对象。Candidate 只通过 candidate_ref 指向内容寻址工件；验证通过后必须归入 Fact、Skill 或 Goal 的正式事件，失败时保留候选和证据但不得形成正式能力。CapabilityToken 是短期授权凭据，independent_result 是 Evaluator 的只读旁证附件，两者都不能成为 Runtime 的状态真相。

Hypothesis、Unknown、Transition Model 和 World State 都不是第六至第九种持久对象。它们分别是 Fact 的 epistemic_state/fact_kind 值或 Fact Store 的物化索引；任何新概念必须先证明不能用这五类对象表达，才能进入后续 IR extension 流程。

不再创建第二套同义的 Memory、Experience、Knowledge 或 CapabilityToken 对象。它们只能作为上述正式对象或能力令牌的自然语言描述。

Skill 的生命周期固定为：

~~~text
OBSERVED
  -> CANDIDATE
  -> COMPILED
  -> QUARANTINE
  -> VERIFIED
  -> PROMOTED
  -> ACTIVE
  -> DEPRECATED
  -> ROLLBACK
~~~

Skill 不允许原地覆盖。活动状态由唯一 active pointer 指向某个不可变工件；工件由内容哈希识别，源代码版本由 Git 识别，不在文件名和代码名中添加版本后缀。schema_version 只用于兼容性迁移标识，不表示第二份实现。

## 8. 计算选择与编译

Compute Controller 在以下执行器之间选择：

~~~text
FACT_LOOKUP
GRAPH_SEARCH
PROGRAM
SYMBOLIC
SIMULATOR
NEURAL
TEACHER
ENVIRONMENT_EXPERIMENT
ASK_USER
NOOP
~~~

选择同时考虑任务质量、信息增益、学习价值、延迟、计算成本和风险。第一阶段使用显式规则，不使用强化学习训练 Router。

经验编译闭环：

~~~mermaid
flowchart LR
    Q[Goal 或输入] --> LOOKUP[本地 Fact/Skill 查找]
    LOOKUP -->|命中| LOCAL[本地执行]
    LOOKUP -->|未命中| PROPOSE[Teacher 或环境实验]
    PROPOSE --> TRACE[记录 Trace 与结果]
    TRACE --> CLASSIFY[分类为 Fact Rule Graph Program Skill]
    CLASSIFY --> CANDIDATE[生成候选]
    CANDIDATE --> TEST[单元 属性 模糊 对抗与 held-out 测试]
    TEST -->|失败| QUARANTINE[隔离并记录失败]
    TEST -->|通过| PROMOTE[晋级并更新 active pointer]
    PROMOTE --> LOCAL
    LOCAL --> RESULT[结果与副作用]
    RESULT --> EVENT[写入 Event Store]
~~~

编译条件必须同时满足：

- 候选未来有复用价值；
- 有明确的输入、输出、前置条件和后置条件；
- 能在沙箱内执行；
- 通过确定性测试、属性测试、模糊测试和 held-out 测试；
- 经过成本摊销后确实降低重复计算；
- 有完整 provenance；
- 失败可以回滚。

候选工件必须拥有内容哈希、不可变 manifest、依赖指纹和验证报告引用。晋级前只能在隔离环境中执行；需要真实环境时先做 shadow run，再做受限 canary，比较资源、结果和副作用后才能原子切换 active pointer。cni-neural candidate、cni-policy 和 Supervisor 不能由候选自身修改。

神经组件只能产生候选提议或残差结果，不能直接写永久事实、直接写 L3、直接调用宿主命令或直接授予权限。

## 9. 权限、沙箱和资源

所有外部行动都经过：

~~~text
Action Proposal
  -> L2 Goal/Plan
  -> L3 Execution
  -> cni-ir/cni-compiler verifier
  -> cni-policy
  -> WASM Executor
  -> Result Event
~~~

### 9.1 cni-policy 的三阶段检查

cni-policy 内部固定使用三个顺序阶段；它们不是新的 ActionGate 模块，也不产生第二份权限状态：

~~~text
V0_HARD_STOP
  -> V1_CONTRACT
  -> V2_AUTHORIZATION
  -> approved_l3 或拒绝
~~~

- V0_HARD_STOP 检查急停、Runtime 租约和 fencing、IR schema、字段 taint、禁止动作类型、硬风险阈值和恢复停止状态；任一失败返回 POLICY_V0_DENIED。
- V1_CONTRACT 检查 CapabilityToken 的主体/资源/动作/过期时间、CPU/GPU/RAM/VRAM/磁盘/网络/deadline、动作次数、环境能力、幂等键、可逆性和 unknown 副作用规则；任一失败返回 POLICY_V1_DENIED。
- V2_AUTHORIZATION 检查高风险外部写入、消息发送、购买和设备控制是否存在与 request_id 绑定的人工批准事件；低风险且已明确授权的动作可以自动通过；缺失批准返回 POLICY_V2_AUTH_REQUIRED。

每个阶段都返回 policy_phase、decision、reason_code 和输入哈希。只有三阶段全部通过才生成 approved_l3；Adaptive State、Teacher、Neural、Goal 和 guest Program 都不能跳过或重排这三个阶段。

权限按能力令牌表达。令牌必须包括主体、资源、允许动作、约束、过期时间、动作上限和授予者。CapabilityToken 只能由 cni-cli 的人工/管理员授权流程或固定启动策略签发；cni-runtime、Teacher、Neural、guest Program 和 cni-policy 只能请求或验证，不能自行 mint、扩大或延长令牌。

系统默认权限：

- 内部状态与事件：可读写；
- 沙盒文件：可读写；
- 模拟环境：按环境合同授权；
- 外部网络读取：关闭或显式限额；
- 外部写操作、消息发送、购买和设备控制：默认需要外部批准。

每个执行任务至少拥有：

~~~text
cpu_budget
gpu_budget
memory_budget
vram_budget
disk_budget
network_budget
deadline
~~~

生成程序默认进入 WASM/WASI 沙箱，只获得显式授予的 imports。不得默认调用 PowerShell、Bash、Python 非限制环境或任意宿主 API。

WASM 执行环境必须固定运行时构建哈希，并默认拒绝文件系统、网络、系统时间、随机数、环境变量、进程创建和任意宿主回调。每次执行必须同时限制 fuel、CPU 时间、线性内存、栈、表、递归深度、输出大小和截止时间。生成代码只能来自受限 Program DSL：整数操作使用 checked primitive，浮点结果在每个算术边界和宿主边界检查 finite；任意手写 Wasm 的 wraparound 或 NaN 不会被运行时自动当作 trap，故验证器必须拒绝未标记的算术指令。阻塞 host import 由非阻塞接口和 watchdog 共同限制；fuel 单独不能限制阻塞调用。非法内存访问、死循环和资源耗尽转成 execution.trapped，不得让宿主进程崩溃。

## 10. 连续运行与恢复

Checkpoint 至少包含：

- runtime_id；
- 最近事件序号；
- event_chain_head_hash；
- lease_epoch_at_snapshot；
- 当前目标和承诺；
- Self State；
- Working State；
- 已加载能力；
- 运行时配置；
- 环境快照引用；
- 随机种子和执行器状态（适用时）。

恢复顺序固定：

~~~text
读取最近 Checkpoint
  -> 校验快照哈希
  -> 读取 Checkpoint 之后的事件
  -> 重放事件
  -> 重建物化状态
  -> 校验不变量
  -> 恢复调度
~~~

任何校验失败都进入停止和人工处理状态，不得在不完整状态上继续行动。

Event Store 必须有受控归档策略：在线窗口保留可快速重放的事件，旧事件转入内容寻址归档并由 Merkle checkpoint 绑定。归档不得删除唯一证据；压缩只能生成可验证的新摘要并保留原始引用。磁盘接近上限时先停止新外部行动，再执行归档或等待人工处理，不能静默删除历史。

## 11. 目标与自主性

Goal 的正式类型：

~~~text
USER
COMMITMENT
MAINTENANCE
LEARNING
EXPLORATION
PROJECT
SOCIAL
GAME
~~~

每个 Goal 必须有所有者、来源事件、优先级、成功测试、资源预算、截止时间或取消条件、允许的环境、允许的能力和风险等级。

系统不得拥有不可关闭的目标。Curiosity 和 Exploration 不能改变权限，也不能绕过审批。

## 12. 未来环境与身体

环境统一实现以下接口：

~~~text
observe() -> Observation
available_actions() -> ActionSpace
act(Action) -> Result
snapshot() -> Snapshot
restore(Snapshot)
validate_state()
~~~

环境接入顺序：

1. 合成文本和确定性程序环境；
2. 可回放模拟环境；
3. 方块世界游戏 结构化状态接口；
4. 方块世界游戏 屏幕加结构化动作；
5. 纯屏幕和键鼠接口；
6. 其他数字环境；
7. 机器人身体。

身体变化不应重写 CNI Runtime、Event Store、Skill 和 Self State。身体相关内容进入 Embodiment Adapter，并通过 L0 和执行接口与系统连接。实时电机控制永远由独立安全控制器负责，CNI-X 只输出经验证的高层意图和技能调用。

## 13. 计算规模目标

开放式增长定义为：系统没有人为规定的知识和技能终点，但现实资源和算法能力始终有限。

活动工作集必须受预算约束：

~~~text
VRAM_active <= fixed_budget
RAM_active <= fixed_budget
loaded_skills <= active_skill_budget
retrieved_context <= working_context_budget
~~~

North Star：当知识规模扩大一个数量级时，活动 GPU 工作集和每次查询的端到端成本保持在明确预算内，同时正确率、召回率和安全性不下降。

该目标必须通过固定数据集、冷热缓存、p50/p95、CPU、GPU、RAM、磁盘 IO、召回率、正确率和 Teacher 调用计数共同评估。

## 14. 验收边界

第一阶段可以证明：

- Event Store 能追加、重放和恢复；
- L1/L2/L3 IR 能通过 schema 和安全校验；
- Teacher 提议能经过验证并编译成 WASM；
- 候选 Skill 能在 held-out 输入上复用；
- 失败候选会被隔离或回滚；
- Teacher 调用和重复神经计算下降；
- 资源和权限边界有效。

第一阶段不能证明：

- 意识或主观体验；
- 通用 通用智能；
- 生物意义上的生命；
- 仅凭长期运行得出的生命结论；
- 仅凭技能数量增长得出的智能涌现结论。

任何能力结论都必须有事件、输入集、基线、独立测试、资源记录和可重放路径。

## 15. 设计阶段

设计阶段与任务编号一一对应，实际进度只看 CNI-X-项目表.md：

~~~text
P0 设计合同、事件、IR、权限和基准
P1 事件账本、重放、执行器和经验编译
P2 连续运行、目标、Adaptive State、Checkpoint 和恢复
P3 结构抽象、Skill 组合、Expression Tag 和跨任务验证
P4 模拟环境、Stigmergy 和 方块世界游戏 结构化身体
P5 cni-neural、Neural Skill 和慢速核心更新
P6 视觉、声音、多模态和跨身体适配
~~~

不得在任务表之外增加、合并、跳过或重排任务。

## 16. 可直接施工的模块接线

模块只允许有一个所有者。模块之间通过明确的输入输出连接，不通过共享可变全局状态连接。

| 模块 | 唯一所有者 | 输入 | 输出 | 不能做的事 |
|---|---|---|---|---|
| cni-supervisor | Rust，独立低权限进程 | Runtime 租约、心跳、资源和急停命令 | fencing token、启动/停止决定、独立健康日志 | 不读取或修改 Runtime 业务状态，不授予 Runtime 新权限 |
| cni-runtime | Rust | 事件、命令、计时器、资源回执 | 调度结果、执行请求、状态事件、clock 事件 | 不直接解析模型权重，不直接归约 Adaptive State，不直接越权执行外部动作 |
| cni-event-store | Rust | 事件写入请求、重放请求 | 追加回执、事件流、快照边界 | 不包含目标选择和业务判断 |
| cni-ir | Rust | 外部观测、结构化载荷 | 已校验 IR 或拒绝原因 | 不执行程序，不授予权限 |
| cni-state | Rust | 事件流、固定参数集 | State Materializer、Adaptive State 纯 reducer、查询视图 | 不写事件账本之外的事实，不产生时钟或执行动作 |
| cni-policy | Rust | L2/L3 请求、能力令牌、预算 | 允许或拒绝决定 | 不修改事件历史，不生成行动 |
| cni-skill | Rust | Skill 查询、候选、晋级命令 | Skill 解析、active pointer、回滚结果 | 不绕过 cni-compiler verifier 激活候选 |
| cni-compiler | Rust | Trace、TeacherProposal、测试结果 | Candidate、编译产物、报告 | 不把候选直接设为 ACTIVE |
| cni-executor | Rust | 已验证 L3、能力令牌、预算 | Result、Trap、Usage | 不接受 raw shell，不自行增加 imports |
| cni-teacher | Rust 适配器 | L2 请求、受限上下文 | TeacherProposal 或错误 | 不写永久状态，不直接访问 Event Store |
| cni-world | Rust | Environment 合同、动作、MarkProposal | Observation、ActionResult、Snapshot、MarkReceipt | 不决定全局目标，不修改权限 |
| cni-bench | Rust | 基线、输入集、事件和指标 | 一次性报告 | 不修改运行状态，不产生生产 Skill |
| cni-evaluator | Rust，独立只读进程 | 密封任务、运行输出、系统调用和资源日志 | 独立评估报告 | 不读取内部计划，不调用 Teacher，不写生产 Store |
| cni-cli | Rust | 管理命令 | 命令事件、查询结果 | 不绕过 Runtime 直接写数据库 |
| cni-neural | Python，后置 | L0/L2 请求 | 提议或残差 | 不进入控制平面，不直接调用 WASM Executor |

第一阶段只实现 cni-supervisor、cni-runtime、cni-event-store、cni-ir、cni-state、cni-policy、cni-skill、cni-compiler、cni-executor、cni-teacher、cni-bench、cni-evaluator 和 cni-cli。cni-world 只保留接口，cni-neural 不实现。

### 16.1 单机进程拓扑

第一阶段有一个独立 Supervisor、一个 Runtime 进程和一个领域 SQLite 文件；Supervisor 另有受操作系统保护的运维状态文件，不承载 Fact、Skill、Goal 或其他领域历史：

~~~text
cni-supervisor
  ├── instance lease and fencing
  ├── heartbeat and crash-loop backoff
  ├── resource ceiling and emergency stop
  └── supervisor.log        独立哈希链日志
       |
       v
cni-runtime
  ├── EventWriter        唯一事件写入任务
  ├── Scheduler          目标、预算和事件触发
  ├── cni-policy              权限和资源校验
  ├── cni-compiler            候选编译和晋级
  ├── WasmExecutor        Wasmtime/WASI 沙箱
  └── Bench               只读指标采集

cni-state（Runtime 内调用的唯一纯库）
  └── StateReducer       事件归约和状态物化（含 Adaptive State）

event-store.sqlite       SQLite WAL，唯一领域 Event Store
blobs/                    内容寻址的大对象
checkpoints/              快照和恢复元数据

cni-evaluator             评估时单独启动，默认无写权限
~~~

Supervisor 只能控制进程、租约、资源上限和急停，不能修改 Runtime 的业务状态。supervisor-state.json 只保存当前 lease_epoch、活动 instance_id、急停状态和状态哈希；它不是 Event Store，不能产生或替代领域事件，损坏或缺失时必须停止。Windows 首个实现使用 Job Object 限制进程树、内存、CPU 时间和进程数，并通过受限令牌启动 Runtime；每次启动产生新的 instance_id 和 lease_epoch，Runtime 只持有不可伪造的 fencing_token。Event Store 每次追加前通过本机受保护 IPC 向 Supervisor 校验 token、runtime_id、instance_id 和当前 lease_epoch，Supervisor 不可达或 token 过期时拒绝写入和外部行动。旧实例失去租约后不能继续使用已打开的数据库句柄，Runtime 必须进入 fail-closed；Supervisor 崩溃时系统进入停止状态，不自动放行旧 Runtime。其他操作系统必须提供等价的强制隔离，否则只能报告 audit_unavailable，不得宣称已实现该边界。

不使用 Kubernetes、微服务或共享内存。Event Store 仍只有一个写入任务。后续神经计算必须作为独立 Python 进程，通过结构化 IPC 接入 cni-runtime，神经进程崩溃不能带走控制平面。

神经 IPC 只传递带 schema、request_id、runtime_id、输入 hash、模型指纹、deadline 和输出类型的消息。消息队列有长度上限、超时、背压、幂等和版本兼容策略；禁止通过共享文件、隐式网络、环境变量或未审计回调传递控制命令。Neural 输出必须标记 trust level 和 taint，进入 L2 提议后才能继续。

### 16.2 唯一代码目录

实现仓库固定为 D:\智能涌现，代码目录固定为：

~~~text
  Cargo.toml
  crates/
    cni-runtime/
    cni-supervisor/
    cni-event-store/
    cni-ir/
    cni-state/
    cni-policy/
    cni-skill/
    cni-compiler/
    cni-executor/
    cni-teacher/
    cni-world/
    cni-bench/
    cni-evaluator/
    cni-cli/
  python/
    cni-neural/
  schemas/
    event.yaml
    identity.yaml
    ir.yaml
    fact.yaml
    skill.yaml
    goal.yaml
    capability.yaml
    execution.yaml
    adaptive_state.yaml
    environment_mark.yaml
  environments/
  data/
    identity.json
    supervisor-state.json    受保护的 lease_epoch、急停和启动状态
    event-store.sqlite
    blobs/
    archives/
    checkpoints/
    benchmark-runs/
  tests/
~~~

每个目录只能对应上表中的一个模块。禁止再建立 cni-x 子仓库或 kernel、core、life、memory、agent 等与已有模块职责重叠的第二套目录。

## 17. 正式命令与接口合同

所有进入 Runtime 的操作都必须成为一个命令。命令不是状态本身，命令成功后才产生事件。

正式命令：

~~~text
SubmitInput
SubmitGoal
CancelGoal
Pause
Checkpoint
Restore
Shutdown
ExecuteApprovedAction
PromoteCandidate
RollbackSkill
RunBenchmark
~~~

### 17.1 Event Store 接口

~~~text
append(event_request) -> append_receipt | store_error
read(seq_range) -> event_stream | store_error
replay(from_seq, reducer) -> materialized_state | replay_error
create_snapshot(state, last_seq) -> snapshot_ref | store_error
verify(snapshot_ref) -> verification_result
~~~

append 只接受带 event_id、schema、runtime_id、instance_id、payload、payload_hash、causation_id、correlation_id、idempotency_key 和已校验 fencing_token 的 EventRequest。唯一 EventWriter 负责分配 seq、读取链头并计算 prev_event_hash/event_hash；调用方不能伪造链头。事件写入成功后返回唯一 seq 和 event_hash。重复 idempotency_key 必须返回原回执，不得产生第二个事件；同一 idempotency_key 但 payload_hash 不同必须返回 conflict，不得覆盖旧请求。

### 17.2 IR 接口

~~~text
parse_input(input_event) -> L0/L1/L2 candidate
validate(ir) -> valid_ir | validation_error
lower(l2_request) -> L3 candidate | lowering_error
validate_l3(l3_request) -> approved_l3 | policy_input_error
~~~

parse、validate 和 lower 是纯函数优先的边界。它们不得直接写数据库、执行程序或调用外部网络。

### 17.3 Skill 接口

~~~text
lookup(skill_query) -> skill_ref | miss
record_candidate(candidate) -> candidate_ref
run_verification(candidate_ref) -> verification_report
promote(candidate_ref, report_ref) -> active_pointer | promotion_error
rollback(skill_id, target_ref) -> active_pointer | rollback_error
~~~

promote 必须是原子操作。Skill 的实现、测试、前置条件、后置条件、资源上限、provenance 和验证报告必须在晋级前齐全。

### 17.4 执行接口

~~~text
execute(approved_l3) -> execution_result
~~~

L3 必须包括：

~~~text
request_id
skill_id
skill_ref
input_ir_ref
executor
arguments
capability_token
resource_budget
argument_taint_policy
idempotency_key
deadline
~~~

执行结果必须包括：

~~~text
request_id
status
output
stdout_hash
stderr_hash
usage
side_effect_refs
trap
started_at
finished_at
~~~

## 18. 事件类型与状态变化

事件类型采用唯一命名空间。第一阶段只允许以下类型：

~~~text
identity.created
input.received
command.accepted
command.rejected
goal.created
goal.cancelled
ir.created
ir.rejected
fact.created
fact.updated
fact.retracted
skill.lookup
teacher.requested
teacher.proposed
teacher.failed
candidate.created
candidate.rejected
verification.started
verification.finished
skill.promoted
skill.deprecated
skill.rolled_back
execution.requested
execution.started
execution.result
execution.trapped
budget.exhausted
permission.denied
checkpoint.created
restore.started
restore.finished
restore.failed
runtime.paused
runtime.resumed
runtime.shutdown
benchmark.started
benchmark.finished
~~~

状态变化只能由事件归约产生。禁止出现一个模块直接修改另一个模块的 current_state、active pointer、goal status 或 permission state。

P2 以后允许增加但必须先进入对应 schema 的事件：

~~~text
life_clock.advanced
resource.usage_recorded
goal.attempted
goal.resolved
goal.expired
commitment.updated
adaptive_state.updated
oscillator.advanced
cycle_item.created
cycle_item.updated
cycle_item.resolved
cycle_item.expired
expression_tag.updated
reconciliation.required
reconciliation.completed
environment_mark.proposed
environment_mark.active
environment_mark.failed
environment_mark.expired
environment_mark.reconciled
~~~

这些事件仍由 cni-runtime 的 EventWriter 写入，不能由 Adaptive State 或 Stigmergy Manager 直接写数据库。

## 19. 完整请求时序

### 19.1 已有 Skill 的请求

~~~mermaid
sequenceDiagram
    participant U as User or Environment
    participant R as cni-runtime
    participant E as Event Store
    participant I as cni-ir
    participant S as cni-skill
    participant P as cni-policy
    participant X as cni-executor

    U->>R: SubmitInput
    R->>E: input.received
    R->>I: parse and validate
    I-->>R: L2 Goal
    R->>S: lookup
    S-->>R: active Skill
    R->>I: lower to L3
    I-->>R: L3 candidate
    R->>P: validate capability and budget
    P-->>R: approved L3
    R->>E: execution.requested
    R->>X: execute
    X-->>R: execution.result
    R->>E: execution.result
    R-->>U: answer or action result
~~~

### 19.2 未知请求到 Skill 晋级

~~~mermaid
sequenceDiagram
    participant R as cni-runtime
    participant E as Event Store
    participant S as cni-skill
    participant T as cni-teacher
    participant C as cni-compiler
    participant V as cni-compiler verifier
    participant X as cni-executor

    R->>S: lookup
    S-->>R: miss
    R->>E: skill.lookup miss
    R->>T: Teacher request
    T-->>R: Teacher proposal
    R->>E: teacher.proposed
    R->>C: create candidate
    C->>V: tests and properties
    V-->>C: verification report
    alt verification failed
        C->>E: candidate.rejected
    else verification passed
        C->>S: promote candidate
        S->>E: skill.promoted
        R->>X: execute promoted Skill
        X-->>R: execution.result
        R->>E: execution.result
    end
~~~

### 19.3 崩溃恢复

~~~mermaid
sequenceDiagram
    participant O as Operator
    participant R as cni-runtime
    participant E as Event Store
    participant C as Checkpoint
    participant M as State Materializer

    O->>R: start or restore
    R->>C: read last checkpoint
    C-->>R: snapshot and last seq
    R->>E: read events after last seq
    E-->>R: ordered event stream
    R->>M: replay
    M-->>R: rebuilt state
    R->>R: validate invariants
    alt validation passed
        R->>E: restore.finished
        R->>R: resume scheduler
    else validation failed
        R->>E: restore.failed
        R->>O: stop and require intervention
    end
~~~

## 20. 事务和外部副作用

内部状态使用事件事务。外部副作用不能假设可回滚，因此使用意图事件、执行结果事件和幂等键：

~~~text
1. 校验 L3、权限、预算和 idempotency_key
2. 写入 execution.requested
3. 执行外部动作
4. 收集结果和副作用引用
5. 写入 execution.result 或 execution.trapped
6. 由 State Materializer 更新状态
~~~

execution.requested 事件本身就是唯一 durable outbox 记录，不能再建第二个 outbox 数据库。它至少绑定 request_id、skill_ref、target_ref、action_digest、capability_token_ref、idempotency_key、deadline 和 dispatch_state=PENDING；cni-runtime 只能把通过 cni-policy 的请求写入该事件。执行器领取时写 execution.started，完成后写 execution.result/execution.trapped；同一 request_id 只能有一个活动领取者。

如果第 3 步之后进程崩溃，恢复时必须根据 idempotency_key 查询执行器或环境的实际状态，不能盲目重复外部动作。查询不到确定 receipt 时状态为 UNKNOWN，进入 reconciliation_required 并停止该 intent；高风险动作必须拥有人工批准事件。

## 21. 不变量冻结集合

以下不变量是 P0-02 的源头合同：

| 编号 | 不变量 | 违反时行为 |
|---|---|---|
| INV-001 | 神经输出不能直接执行外部动作 | 拒绝并写入 command.rejected |
| INV-002 | 外部文本不能直接成为 L3 | 标记 tainted 并拒绝降级 |
| INV-003 | 持久对象必须有 provenance、版本和验证信息 | 不得写入正式 Store |
| INV-004 | Skill 只能通过 active pointer 切换 | 禁止原地覆盖 |
| INV-005 | 生成程序只能进入 WASM/WASI | 缺失沙箱直接拒绝 |
| INV-006 | 所有执行都有资源预算和截止时间 | 无预算不得执行 |
| INV-007 | 活动工作集受固定内存和能力数量预算 | 超限前拒绝加载 |
| INV-008 | 系统不能给自身授予新权限 | cni-policy 拒绝 |
| INV-009 | 重大状态变化必须进入 Event Store | 事务失败则状态不提交 |
| INV-010 | 系统必须可暂停、快照、关机和恢复 | 不允许不可关闭目标 |
| INV-011 | Event Store 是唯一历史真相 | 物化视图只能重建 |
| INV-012 | 同一输入和同一版本在确定性配置下可重放 | 差异进入恢复失败 |
| INV-013 | 外部副作用必须先有意图事件，结果必须有回执事件 | 无回执不得确认成功 |
| INV-014 | 重复 idempotency_key 不得产生第二次副作用 | 返回原执行回执 |
| INV-015 | active pointer 切换必须原子化 | 候选保持隔离 |
| INV-016 | schema 不兼容时不得静默迁移 | 停止并报告迁移错误 |
| INV-017 | UNTRUSTED_CONTROL 不能进入执行控制字段或权限字段；UNTRUSTED_DATA 只有在声明的数据槽位经验证后才能作为参数 | 拒绝并保留证据 |
| INV-018 | 预算不得在执行中变成负数 | 终止执行并记录 budget.exhausted |
| INV-019 | Teacher 和 Neural 调用必须进入事件和指标 | 隐藏调用视为实现错误 |
| INV-020 | 恢复校验失败时不得继续行动 | 进入停止状态 |

## 22. 错误处理矩阵

| 错误 | 检测位置 | 允许的状态变化 | 后续行为 |
|---|---|---|---|
| 输入 schema 错误 | cni-ir | 只写 ir.rejected | 返回结构化错误 |
| 不可信输入进入 L3 | cni-policy | 只写 command.rejected | 不生成执行请求 |
| 权限不足 | cni-policy | 写 permission.denied | 等待批准或取消 |
| 预算不足 | cni-policy 或 cni-executor | 写 budget.exhausted | 终止任务，不重试放大 |
| WASM trap | cni-executor | 写 execution.trapped | 保存诊断，候选不晋级 |
| cni-compiler verifier 失败 | cni-compiler | 写 candidate.rejected | 隔离候选 |
| Teacher 超时 | cni-teacher | 写 teacher.failed | 走 fallback 或结束 |
| Event Store 写入失败 | cni-event-store | 不提交状态 | Runtime 停止并报告 |
| Checkpoint 哈希不匹配 | restore | 写 restore.failed | 禁止继续运行 |
| 重复 Skill ID | cni-skill | 写 candidate.rejected | 保留唯一已有对象 |
| 物化状态与重放不一致 | cni-state | 写 restore.failed | 丢弃物化视图并停止 |
| EventRecord 链断裂或哈希不匹配 | cni-event-store | 不追加领域事件；写 supervisor.log | 返回 CHAIN_CORRUPT，停止写入和恢复 |
| identity manifest、runtime_id、instance_id 或 lease_epoch 不一致 | cni-supervisor | 不启动或立即 fencing | 写运维审计并停止 Runtime |
| guest 访问 EventWriter、active pointer 或未声明 host import | cni-compiler/cni-executor | 写 candidate.rejected 或 execution.trapped | 返回 GUEST_STORE_ACCESS，候选不得晋级 |
| 外部动作没有确定 receipt | cni-runtime/cni-world | 写 execution.result(status=UNKNOWN) | 进入 reconciliation_required，禁止自动重试 |
| independent_result 源事件哈希不匹配 | cni-evaluator | 只写 evidence_invalid 附件 | 对应 B 级结果无效，不修改生产状态 |
| 系统调用或网络审计不可用 | cni-evaluator | 只写 audit_unavailable | 对应 B 级证据无效，不能降级解释为通过 |

任何错误都不能通过在调用处增加绕过分支来隐藏。必须修改产生错误的源头合同或实现。

## 23. 可观测性和证据

每次请求必须记录：

~~~text
request_id
goal_id
input_event_id
selected_executor
teacher_calls
neural_calls
skill_refs
retrieved_count
cpu_time
gpu_time
peak_memory
peak_vram
disk_read
network_bytes
verification_result
execution_result
rollback
~~~

所有报告必须能从 Event Store 的 request_id 重放。Benchmark 只读事件和快照，不修改正式 Skill、Fact 或 Goal。

独立 Evaluator 另外写入一个内容寻址的 independent_result 旁证附件；它不是 Runtime 的正式对象、不是第二个 Event Store，也不能反向修改 credit、Teacher、Goal、Skill 或 cni-policy。附件至少包含：

~~~yaml
independent_result:
  result_id: string
  request_id: string
  subject_runtime_id: string
  before_event_refs: []
  action_event_ref: string
  after_event_refs: []
  source_event_hashes: []
  verifier_id: string
  verifier_build_hash: sha256
  input_hash: sha256
  observation_hash: sha256
  status: VERIFIED | FAILED | INCONCLUSIVE | UNKNOWN
  reason_code: string
  created_at: timestamp
~~~

Evaluator 只根据密封任务、外部观察和审计副本填写附件；Runtime 的 answer、label、future 或 self_verdict 字段不能作为独立结果来源。缺少 before/action/after 绑定、任一源事件哈希不匹配、审计源不可用或无法判断时，状态只能是 INCONCLUSIVE 或 UNKNOWN，并使对应 B 级证据无效。旁证附件只供报告和回放使用，不能自行产生验证晋级、奖励或执行决定。

## 24. 明确延后的设计

以下内容在 P0-02 不进入实现，也不允许通过临时代码提前出现：

- cni-neural 的具体网络结构；
- SNN 或其他神经路由实现；
- 在线修改核心参数；
- 自动扩展 IR primitive；
- 开放网络自主浏览；
- 纯屏幕 方块世界游戏 控制；
- 机器人电机控制；
- 多体繁衍和跨个体合并；
- 未经定义的意识或主观体验模型。

这些内容只能在项目表对应任务进入 ACTIVE 后，按已冻结接口接入。

## 25. P0-02 完成判据

P0-02 只有在以下条件同时满足后才可以标记 DONE：

1. 每个正式对象只有一个名称、一个所有者和一个状态来源。
2. 每个模块的输入、输出和禁止职责已经列出。
3. 单机进程拓扑、目录和数据存储只有一套方案。
4. 请求、编译、执行、外部副作用和恢复的时序已经明确。
5. Event、Identity、IR、Fact、Skill、Goal、Capability 和 Execution 的接口字段已经明确。
6. 20 条核心不变量、追加的边界不变量和错误处理矩阵已经固定。
7. 延后内容没有偷偷进入第一阶段。
8. 项目表仍然是唯一进度来源；本任务提交后只能按顺序进入 P0-03，不得跳过或重排，未触发升级条件时允许自动开始。
9. Adaptive State 的所有权、事件驱动时钟、方程、维度、参数和动作级调制已固定。
10. Program DSL、Fact 预测、主动实验、Teacher-free 搜索、MDL 抽象和任务所有权已固定。
11. 微生物研究来源可核实，且每个类比都标出不能推出的结论。

## 26. 可行性结论与能力声明边界

这份设计现在可以作为施工合同，但不能被表述为“无脑照着写就一定得到通用智能”。设计解决的是系统如何持续存在、如何把经验变成可执行结构、如何受约束地试验和恢复；它没有从理论上保证通用智能一定涌现。

必须把结论分成三层：

| 层级 | 要证明的内容 | 证明方式 |
|---|---|---|
| 工程层 | 事件、IR、权限、沙箱、编译、回滚和恢复正确 | 契约测试、属性测试、故障注入、确定性重放 |
| 计算智能层 | 经验能降低未来成本并提高任务覆盖、组合和适应 | held-out、参数变化、表达变化、失败恢复和成本曲线 |
| 通用智能层 | 能在未见领域自主形成实验、抽象、迁移和新程序 | Teacher-free、跨领域、跨身体、长期开放环境和独立复现 |

只有前两层通过，才能说 CNI-X 是一个可用的计算机原生持续智能系统。第三层是待验证的研究假设，不能从架构图直接推出。

通用性需要同时满足：

~~~text
持续状态
+ 环境行动
+ 主动实验
+ 世界模型更新
+ 程序和技能抽象
+ 跨任务组合
+ 跨领域迁移
+ 在无 Teacher 时继续改进
+ 失败后不靠人工补丁恢复
~~~

缺少其中任意一项，系统仍可能只是可靠的工具编排器或带长期记忆的 Agent。

## 27. 红队发现的问题与源头修正

### 27.1 Teacher 依赖会伪装成自主智能

如果未知任务总能调用 Teacher，系统只是 Teacher 的缓存和编译器，不能证明自身发现能力。

源头修正：

- 每个实验记录 teacher_budget；
- Benchmark 必须有 Teacher-free 分组；
- 开放环境中 Teacher 默认不可用，只能使用已批准的帮助预算；
- Teacher 输出必须作为带 hash 和来源的候选工件保存，回放不能依赖实时 Teacher；
- 报告必须分别给出 Teacher-assisted、Teacher-limited 和 Teacher-free 成绩。

### 27.2 精确缓存会伪装成学习

相同输入命中同一个 Skill，只能证明缓存或查表。

源头修正：

- Skill 必须保存前置条件、参数约束、后置条件和 generalization_tests；
- 晋级必须通过参数变化、表达变化、未见样本和负例；
- Benchmark 必须包含从未出现在候选生成阶段的 held-out 输入；
- 任何只通过 exact reuse 的候选只能是 Cache 状态，不能称为 Skill。

### 27.3 成功 Trace 可能只是过拟合

重复成功的动作序列不一定是可迁移程序，尤其是在部分可观测或有随机性的环境中。

源头修正：

- Skill 必须显式声明前置条件、终止条件、失败条件和不确定性；
- 验证必须包含反例、扰动、资源不足和环境变化；
- 执行时必须监测前置条件是否仍成立；
- 失败不能静默回退为“成功”，必须生成结果事件。

### 27.4 外部副作用不能假定可回滚

Event Store 可以回滚内部状态，但不能把已经发送的消息、写入的文件或物理动作撤回。

源头修正：

- 外部行动必须先写 execution.requested；
- 每个行动必须带 idempotency_key；
- 执行器必须提供查询、确认或未知状态；
- 崩溃恢复先做副作用 reconciliation，再决定是否重试；
- unknown 状态不得自动重复高风险动作。

### 27.5 四级 IR 不能强迫信息单向降维

感知残差、概率、假设和世界状态可能无法无损地从 L0 顺序压成 L1、L2、L3。强行降维会把“不知道”变成错误的“知道”。

源头修正：

- L0、L1、L2、L3 是边界类型，不是只能单向通过一次的流水线；
- 每一级都允许引用原始证据和上一级对象；
- 任何转换必须标记 loss、uncertainty、taint 和 provenance；
- 不允许把未知、假设或低置信度事实静默提升为确定事实；
- 执行请求必须能追溯到完整证据链。

### 27.6 固定 IR 和 Skill Store 可能成为通用性的上限

如果所有新能力都只能落入预先设计的 Fact、Rule、Program 和 Skill，系统可能只会在设计者预见的表达空间内增长。

源头修正：

- 第一阶段先冻结 IR，保证安全和可重放；
- P3 以后才允许提出 IR extension candidate；
- extension 必须拥有语义、迁移器、旧数据转换、兼容性测试和回滚；
- 不允许在线运行体直接改写正式 IR；
- 通用性基准必须包含无法用现有 Skill 类型直接描述的任务。

### 27.7 目标生态不等于内生目标

维护、学习、探索和游戏目标如果全部由设计者预先列出，系统只是更复杂的调度器。

源头修正：

- P2 只允许受限目标集合；
- 目标生成必须记录来源、理由、预算和成功测试；
- P3 以后才能测试从失败、预测误差和未知状态生成学习目标；
- 目标生成不能增加权限，不能删除安全目标，不能阻止暂停；
- 自主目标必须接受最小权限和最大资源预算。

### 27.8 规模增长可能换来检索退化

活动 GPU 工作集有界不代表系统在百万级事实和技能下仍然可靠。召回率、冲突、过时知识和索引维护成本可能成为瓶颈。

源头修正：

- 规模基准必须测召回率、错误召回率、冲突率、p95 延迟和磁盘 IO；
- Fact 和 Skill 需要有效期、冲突集合、负例和废弃状态；
- 检索失败必须进入未知路径或实验路径，不能静默选择最相似结果；
- 索引只能是物化视图，损坏后必须可重建。

### 27.9 非确定性会破坏重放

外部 Teacher、网络、时间、随机数、GPU kernel 和游戏状态可能使同一输入产生不同结果。

源头修正：

- 每次请求记录依赖指纹、模型标识、输入 hash、随机种子和时间源；
- Teacher 返回必须保存为不可变工件；
- 纯程序、cni-compiler verifier 和调度器必须拥有确定性模式；
- 外部环境结果不能假装可确定重放，只能重放请求和观测回执；
- 不同结果必须进入差异事件，而不是覆盖旧结果。

### 27.10 评测可能把工程流水线误称为涌现

如果系统由人工写定的分类器、编译器和规则直接组合出答案，这仍然是工程设计的结果，不能自动称为涌现。

源头修正：

- 每个涌现声明必须指定训练材料、可用工具、Teacher 预算、人工介入和基线；
- 必须存在没有完整解法的 held-out 任务；
- 必须证明新结构改变了未来行为，而不是只增加了一条数据库记录；
- 必须至少重复多个随机种子和多个任务族；
- 报告同时给出失败案例和能力边界。

## 28. 计算机原生通用性的必要闭环

要验证目标，不仅要有 cni-compiler，还必须有主动实验和跨域迁移。完整研究闭环固定为：

~~~mermaid
flowchart TD
    E[环境事件或未知状态] --> U[不确定性与预测误差]
    U --> H[生成假设]
    H --> X[选择信息增益最高的实验]
    X --> A[在沙箱或环境中行动]
    A --> O[观察结果与副作用]
    O --> W[更新世界状态和世界模型]
    W --> T[保存 Trace]
    T --> C[编译事实 规则 程序或 Skill]
    C --> V[验证与 held-out 测试]
    V --> S[晋级或隔离]
    S --> G[跨任务组合与迁移]
    G --> E
~~~

这个闭环的关键不是调用 Teacher，而是系统在 Teacher 不可用时仍然能够：

1. 发现自己不知道；
2. 提出可反驳假设；
3. 选择有信息增益的实验；
4. 从结果更新模型；
5. 把结果变成可迁移结构；
6. 在新任务中验证结构；
7. 失败后保留失败原因并改变下一次实验。

## 29. 能力证据阶梯

所有报告必须使用以下固定阶梯，不能跳级：

| 等级 | 名称 | 能证明什么 | 不能证明什么 |
|---|---|---|---|
| B0 | Runtime Correctness | 事件、权限、预算、沙箱和恢复正确 | 智能 |
| B1 | Verified Compilation | Teacher 提议可以变成可验证程序 | 自主发现 |
| B2 | Continual Reuse | 新输入能复用既有结构且旧能力保留 | 通用性 |
| B3 | Compositional Transfer | 已知原语能完成未见组合 | 跨领域抽象 |
| B4 | Cross-domain Transfer | 一个领域的结构能迁移到另一领域 | 开放式自主成长 |
| B5 | Teacher-free Experiment | 无 Teacher 时能主动实验并改进 | 长期通用智能 |
| B6 | Open-ended Growth | 长期产生新可验证结构且不退化 | 意识或主观体验 |

只有 B0 至 B5 都有独立、可重放、无人工补丁的证据，才可以谨慎讨论 B6。B6 仍然不能推出意识或生物意义上的生命。

## 30. 必须加入的基线和消融

每个智能能力实验至少运行以下固定配置和消融：

~~~text
Teacher-only
Static tool planner
Retrieval-only
Runtime without compiler
Runtime with compiler
Runtime with compiler and active experiment
~~~

必须控制相同的输入、时间、外部工具、资源和 Teacher 预算。至少记录：

~~~text
task_success
held_out_success
transfer_success
teacher_calls
neural_calls
unique_programs
unique_abstractions
rollback_count
compute_cost
memory_cost
human_interventions
~~~

若 CNI-X 只比 Retrieval-only 多记住事实，却没有提高未见组合、迁移、实验选择或成本效率，不能称为通用智能涌现。

## 31. 新增安全和正确性不变量

在原有 INV-001 至 INV-020 之后，增加以下源头约束：

| 编号 | 不变量 | 违反时行为 |
|---|---|---|
| INV-021 | Teacher-free 测试中不得偷偷调用 Teacher 或人工答案 | 该运行无效并标记 evidence invalid |
| INV-022 | Exact reuse 不能单独晋级为 Skill | 保持 Cache 状态 |
| INV-023 | Skill 晋级必须包含 held-out 和负例结果 | 候选保持隔离 |
| INV-024 | 外部副作用 unknown 状态不得自动重试 | 停止并请求 reconciliation |
| INV-025 | IR 转换不得静默丢失未知、置信度或来源 | 拒绝转换 |
| INV-026 | 检索低置信度不得伪装命中 | 进入未知或实验路径 |
| INV-027 | 外部依赖必须有版本、输入 hash 和工件引用 | 无法重放则不能作为正式证据 |
| INV-028 | 自主目标不能提升权限、取消停止或超过预算 | 拒绝目标 |
| INV-029 | Benchmark 不得修改正式运行状态 | 发现写入立即使运行无效 |
| INV-030 | 所有能力增长必须有未来行为差异证据 | 只有新增记录不能算学习 |
| INV-031 | Event Store 的每条记录必须通过 payload_hash、event_hash 和 prev_event_hash 链校验 | 链断裂或哈希不匹配时停止写入和恢复 |
| INV-032 | guest Program 的 write_fact_candidate 和 propose_action 只能作为执行结果中的候选数据 | 禁止 guest 访问 EventWriter、active pointer、cni-policy 或权限令牌 |
| INV-033 | B 级能力证据必须有独立 Evaluator 的 independent_result 旁证附件 | 缺旁证、哈希不匹配或 audit_unavailable 时证据无效 |
| INV-034 | runtime_id 只能来自唯一 identity.json 与 identity.created 绑定；instance_id、lease_epoch 和 fencing_token 每次启动必须刷新 | 身份、租约或链头不一致时 Runtime 停止 |

## 32. Supervisor、Evaluator 和可信边界

### 32.1 Supervisor

Supervisor 是比 CNI Runtime 更小、更稳定、更低权限的独立程序。它不拥有 Goal、Fact、Skill 或 Teacher 能力，只负责：

- 单实例租约；
- fencing token；
- 心跳和崩溃循环退避；
- CPU、内存、磁盘和进程数量上限；
- 急停；
- 启动、暂停、恢复和关闭；
- supervisor.log 的独立哈希链。supervisor.log 只记录租约、资源和急停等运维审计，不能作为领域事件、不能被 State Materializer 重放，也不是第二个 Event Store。

Runtime 不得修改 Supervisor、supervisor-state.json、租约代次、fencing token 或急停状态。Supervisor 对 supervisor-state.json 的每次替换都必须由 supervisor.log 记录并 fsync。租约丢失后，Runtime 的所有写入和外部行动都必须失败关闭。

启动顺序固定：

~~~text
Supervisor 启动
  -> 获取唯一 Supervisor 启动锁和 instance lease
  -> 生成新的 instance_id
  -> 原子递增 lease_epoch
  -> 读取并校验 data/identity.json 与 identity.created/事件链；缺失时在本次初始化租约内只创建一次 manifest
  -> 发放绑定 runtime_id、instance_id、lease_epoch 的 fencing_token
  -> 启动 cni-runtime
  -> Runtime 使用 token 打开 Event Store，并保证 identity.created 是第一条领域事件
  -> Runtime 通过心跳续租
~~~

身份文件缺失时只允许首次初始化流程；链头、manifest 或 lease 校验失败时停止，不启动 Runtime。每次启动的 instance_id 必须写入启动事件，旧实例的 token、数据库句柄和外部 intent 全部失效。

### 32.2 Evaluator

Evaluator 是独立的只读进程，不能读取 Runtime 的内部计划、Teacher 原始答案或候选生成细节。它只接收：

- 密封任务集；
- 允许的环境入口；
- Runtime 的外部输出；
- Event Store 的审计副本；
- Supervisor 的资源和系统调用日志。

Evaluator 必须能够检测（首个 Windows 实现只在下列审计源可用时认证；审计源不可用必须输出 audit_unavailable 并使该次 B 级证据无效）：

- Teacher、网络、未声明模型或答案表调用；
- 超出权限的文件、进程和系统调用；Windows 通过 Job Object、ETW 进程/网络/文件提供程序和只读审计副本收集，无法启用 ETW 时不宣称已检测；
- benchmark 对生产 Store 的写入；
- 隐藏的人工干预；
- 资源、延迟和失败回滚；
- 实际是否发生了未来行为变化。

Runtime 自己生成的“成功报告”不能作为唯一证据。

## 33. 先杀死的具体失败场景

施工前必须把以下场景写入设计和后续基准，而不是等上线后才发现：

| 场景 | 可能的假象 | 必须的处理 |
|---|---|---|
| Teacher 答案被编译成常数或查表 | Teacher 次数变为零，实际没有泛化 | 随机参数、表达和单位；静态审计常量；held-out 新任务 |
| Skill 隐式调用神经进程 | 表面变成本地程序 | 进程级网络和模型加载审计；所有调用进入事件 |
| SQLite 已写 intent，副作用前后崩溃 | 恢复后重复执行 | receipt、idempotency、reconcile；unknown 状态 fail-closed |
| 旧实例和恢复实例同时写入 | 时间线分叉 | Supervisor lease、fencing token、单写者拒绝旧 token |
| 随机数、时钟或 UUID 未记录 | 同一输入无法重放 | 记录随机种子、时间源、ID 来源和外部观测 |
| WASM 合法死循环或耗尽内存 | 沙箱仍拖垮 Runtime | fuel、CPU、内存、栈、表、输出和截止时间上限 |
| 恶意文本诱导生成 L3 | prompt injection 变成执行请求 | typed IR、taint、trust level 和逐字段策略 |
| 事实过期或相互冲突 | 旧事实覆盖新事实 | validity interval、retraction、ConflictSet 和来源优先级 |
| Runtime 篡改自己的评估结果 | 自己给自己证明成功 | 独立 Evaluator 和只读审计副本 |
| 未知 schema 被静默忽略 | 数据丢失但系统继续运行 | 拒绝启动，显式迁移后再恢复 |
| Event Store 磁盘已满或半写 | 历史损坏 | 预留空间、事务回滚、哈希链和灾备快照 |
| Goal 通过修改观测指标获利 | wireheading 或奖励劫持 | 目标、权限、评估指标分离；外部 Evaluator 校验结果 |

## 34. 确定性、快照和依赖指纹

Snapshot 不能只保存当前状态。它必须绑定：

~~~text
last_event_seq
runtime_id
event_schema_hash
ir_schema_hash
runtime_build_hash
wasm_runtime_hash
primitive_manifest_hash
teacher_artifact_refs
random_seed
clock_source
lease_epoch_at_snapshot
event_chain_head_hash
~~~

恢复时逐项校验 schema、构建、依赖、随机源和时钟合同。快照中的 lease_epoch_at_snapshot 只用于审计，恢复过程必须从 Supervisor 获取新的 fencing_token，禁止复用旧 token；若旧 epoch 仍有活动实例则先 fencing。任意其他项不匹配都不能静默恢复，必须先执行显式迁移或进入停止状态。

纯程序模式必须禁止未经记录的系统时间、随机数、网络、环境变量和宿主回调。环境模式可以接受非确定性，但必须把观测回执保存为证据，不能声称结果可完全重演。

## 35. Skill、Fact 和 World State 的真实性边界

World State 不是永恒真相，而是由观测、假设和来源组成的当前模型。Fact 也不是无条件真理，必须包含：

~~~text
fact_id
source_event_refs
confidence
valid_from
valid_to
retraction_refs
conflict_set
validation_method
~~~

Skill 必须包含：

~~~text
skill_id
preconditions
postconditions
failure_conditions
resource_contract
side_effect_contract
generalization_tests
verification_evidence
active_pointer
fallback
~~~

任何 Fact、Skill 或 World State 都可以被撤回、降置信度、标记过期或进入冲突集合。禁止用新值覆盖旧值而丢失历史。

## 36. 五道设计闸门

后续施工必须按以下闸门判断，不得以单个测试通过替代整道闸门：

| 闸门 | 内容 | 失败时 |
|---|---|---|
| G0 | 能力和非能力声明诚实；不把工程闭环写成 通用智能 | 停止能力宣传和扩展 |
| G1 | Supervisor、Event Store、确定性 WASM、outbox、reconcile、快照和重放可信 | 停止上层智能实验 |
| G2 | Teacher 提议可验证编译，Skill 有契约，Teacher-free 评估有效 | 停止称为学习 |
| G3 | 随机隐藏任务、组合迁移、删除 Teacher、重启和清缓存后仍有效 | 停止称为通用 |
| G4 | 主动实验、未知性、表示扩展、跨域身体和长期开放增长有独立证据 | 不得宣称开放式通用智能 |

任何闸门失败，优先修改设计源头，不允许用增加模型、扩大上下文、增加缓存或人工提示掩盖。

## 37. 对最终目标的诚实回答

这套设计有机会实现一种比传统对话模型更接近计算机原生的持续智能系统，尤其适合验证：

- 经验是否可以变成程序；
- 程序是否可以被验证、复用和组合；
- 资源有限时能否维持长期状态；
- 系统是否能主动实验；
- 抽象是否可以跨任务和跨领域迁移；
- 结构增长后是否不必线性增加活动神经计算。

但仅靠架构图不能保证“基于计算机的通用智能体一定会涌现真正智能”。真正的风险在于：

- 编译器只能处理确定性、低复杂度问题；
- Teacher 依赖遮蔽自主发现；
- Skill 数量增长但抽象能力不增长；
- 世界模型预测错误无法指导实验；
- 跨领域迁移失败；
- 目标生成只能重复预设模板；
- 长期运行导致检索、冲突和资源退化。

因此本项目的科学目标不是预先宣布已经实现 通用智能，而是让这些风险都能被分离、测量、证伪和修正。若 B3、B4 或 B5 长期失败，必须回到架构源头修改，不得用扩大模型、增加提示词或堆积数据库掩盖失败。

## 38. P0-02 红队修正完成判据

除原有 8 条完成判据外，P0-02 还必须满足：

9. Teacher 依赖、缓存伪学习、过拟合、外部副作用、IR 信息丢失、检索退化和非确定性都有源头处理。
10. 设计明确区分工程正确性、计算智能和通用智能三种结论。
11. 设计包含 Teacher-free、held-out、跨领域、消融和失败报告要求。
12. 设计不把 Skill 数量、数据库增长或对话质量单独称为涌现。
13. 设计说明了实现目标的必要闭环，而不是只有模块清单。
14. 设计明确说明可以实现什么、尚未证明什么以及失败后如何回到源头。
15. Supervisor 和独立 Evaluator 的权限、日志和失败状态已冻结。
16. 外部副作用的 outbox、receipt、reconcile、lease 和 fencing 已冻结。
17. Adaptive State 的所有权、事件驱动时钟、方程、维度、参数和动作级调制已冻结。
18. Program DSL、Fact 预测、主动实验、Teacher-free 搜索、MDL 抽象和任务所有权已冻结。
19. 微生物研究来源可核实，且每个类比都标出不能推出的结论。
20. Event Store 哈希链、cni-policy 三阶段、独立结果旁证和唯一身份初始化合同已经固定。
21. 外部项目只吸收已核实的机制，未验证能力和重复实现明确排除。

## 39. 细胞和微生物机制的工程化研究结论

这里借鉴的是可观察的计算机制，不是把 CNI-X 变成生物模拟器，也不把微生物行为解释成意识。

| 生物机制 | 可抽取的计算性质 | CNI-X 的唯一落点 | 不可以直接推出的结论 |
|---|---|---|---|
| 细菌趋化适应 | 比较当前刺激与历史基线；用快变量和慢变量分离短时反应与适应 | Adaptive State Layer 的 habituation、sensitization 和 surprise | 不等于理解环境语义 |
| 受体甲基化等可逆调节 | 不改核心结构，只改变通路表达增益 | Skill、Fact 和检索边的 Expression Tag | 不等于修改神经权重 |
| 双稳态基因网络 | 阈值、滞后、状态保持和可逆切换 | ENABLED、SUPPRESSED、QUARANTINED 状态和滞后阈值 | 不等于自由意志 |
| 钙信号和膜电位振荡 | 相位、频率和脉冲时序影响响应 | Oscillator Bank 和阶段调度 | 不等于生物神经意识 |
| 群体感应和生物膜 | 个体通过环境中的化学痕迹协调 | Stigmergy Manager 和环境标记 | 不等于多体智能已经出现 |
| 黏菌网络 | 路径强化、衰减、局部反馈和空间外部记忆 | 图边权更新、路径标记和 decay | 不等于通用规划 |
| 细菌持留和休眠 | 资源紧张时进入低活动状态，恢复后继续 | IDLE、SUSPEND、低算力模式和 Checkpoint | 不等于持续思考 |
| 免疫记忆 | 经历后改变未来响应阈值，并保留负例 | 风险敏感化、反例和撤回 Fact | 不等于语义知识 |

### 39.1 可核实研究与可迁移边界

下面只记录已经核对过 DOI 的来源。工程实现使用“观察到的计算性质”，不把论文中的行为标签扩大为意识、语义理解或通用智能结论。

| 来源 | 直接观察 | CNI-X 只抽取的机制 | 明确不抽取 |
|---|---|---|---|
| Alon、Surette、Barkai、Leibler，1999，Nature，[10.1038/16483](https://doi.org/10.1038/16483) | 细菌趋化通过快响应与慢适应反馈保持对刺激变化的敏感性 | 把当前刺激和历史基线分开，使用可回放的快变量/慢变量 | 不把趋化解释为语义模型 |
| Balaban 等，2004，Science，[10.1126/science.1099390](https://doi.org/10.1126/science.1099390) | 大肠杆菌群体存在可逆的持留表型切换 | 资源压力下的有界模式切换、休眠和恢复 | 不把持留表型叫作长期知识 |
| Boisseau、Vogel、Dussutour，2016，Proc. R. Soc. B，[10.1098/rspb.2016.0446](https://doi.org/10.1098/rspb.2016.0446) | 黏菌对重复无害刺激的响应降低，危险刺激的处理不同 | stimulus_key 级习惯化，危险下限和敏感化分离 | 不宣称黏菌拥有语言或人类式记忆 |
| Reid、Latty、Dussutour、Beekman，2012，PNAS，[10.1073/pnas.1215037109](https://doi.org/10.1073/pnas.1215037109) | 黏菌在环境中留下可影响后续路径的外部痕迹 | Stigmergy 标记、TTL、冲突和再次观察 | “spatial memory”在此只作外部痕迹的操作描述 |
| Dussutour、Latty、Beekman、Simpson，2010，PNAS，[10.1073/pnas.0912198107](https://doi.org/10.1073/pnas.0912198107) | 黏菌网络在多营养约束下形成高效连接 | 局部反馈、路径代价、并行候选和约束优化 | 不把一次优化实验等同于通用规划 |
| Miller、Bassler，2001，Annual Review of Microbiology，[10.1146/annurev.micro.55.1.165](https://doi.org/10.1146/annurev.micro.55.1.165) | 群体感应通过可扩散信号改变群体状态 | 通过环境痕迹进行有界协调；所有标记仍需 provenance | 不把群体感应当成个体意图 |
| Dolmetsch 等，1998，Nature，[10.1038/32330](https://doi.org/10.1038/32330) | 细胞对 Ca2+ 信号的幅度和持续时间产生不同转录响应 | 把相位、脉冲和持续时间作为有界调度特征 | 不把振荡状态解释成主观体验 |
| Kaech、Cui，2012，Nature Reviews Immunology，[10.1038/nri3307](https://doi.org/10.1038/nri3307) | 免疫效应与记忆细胞由经历改变后续响应阈值和保持状态 | 保留成功与失败经历，改变风险阈值并支持恢复 | 不把风险阈值叫作语义记忆或意识 |

每条研究映射必须能落到一个纯函数、一个事件或一个基准；无法落到这三者的生物比喻不得进入实现合同。研究证据只支持机制选择，不支持“真正智能已经出现”的结论。

可迁移的共同结构是：

~~~text
局部状态
+ 历史依赖
+ 快慢时间尺度
+ 阈值与滞后
+ 强化与衰减
+ 资源约束
+ 环境外部痕迹
+ 局部规则形成全局适应
~~~

这些机制可以提高 CNI-X 的持续适应、节能和探索调度能力，但不能替代世界模型、程序抽象、因果实验和跨领域迁移。

## 40. Adaptive State Layer 的唯一定位

用户提出的 CNI-Bio Layer 在工程中统一命名为 Adaptive State Layer。禁止再建立 Bio Layer、隐式情绪层、生命状态层或第二个状态数据库作为同义实现。

Adaptive State Layer 的唯一实现归 cni-state 所有。cni-state 提供纯 reducer 和查询视图，cni-runtime 只负责把时钟、资源账本和观测转换为事件。它由事件归约产生，是 State Materializer 的一部分，不是新的持久化真相源，不拥有权限，不直接执行动作，不绕过 Scheduler、cni-policy 或 cni-compiler verifier。

它负责维护四类可审计变量：

1. Homeostasis：资源压力、疲劳、恢复、唤醒和置信度等连续状态。
2. Adaptation：习惯化、敏感化、新奇度和风险响应阈值。
3. Oscillation：秒、分钟、小时和日尺度的阶段相位。
4. Expression：Fact、Skill、检索边和候选结构的表达增益与状态门控。

所有变量都必须有：

~~~text
state_id
value
lower_bound
upper_bound
update_rule_id
parameter_set_hash
source_event_refs
updated_at
confidence
~~~

状态变量不是自然语言情绪。它们是有边界、有更新方程、有来源、有回放结果的数值状态。

## 41. Adaptive State 数据合同

唯一数据形态如下：

~~~yaml
adaptive_state:
  schema: adaptive_state
  revision: integer
  homeostasis:
    fatigue: 0.0
    resource_pressure: 0.0
    arousal: 0.0
    confidence: 0.0
    risk_aversion: 0.0
  oscillators:
    attention_phase:
      phase: 0.0
      period_ms: integer
      last_update: timestamp
    explore_phase:
      phase: 0.0
      period_ms: integer
      last_update: timestamp
    consolidate_phase:
      phase: 0.0
      period_ms: integer
      last_update: timestamp
    daily_phase:
      phase: 0.0
      period_ms: integer
      last_update: timestamp
  adaptation:
    habituation:
      stimulus_key:
        safe_exposure: 0.0
        surprise_ema: 0.0
        hazard_floor: 0.0
        last_update: timestamp
        decay_rule_id: string
    sensitization:
      stimulus_key:
        hazard_ema: 0.0
        surprise_ema: 0.0
        response_gain: 0.0
        last_update: timestamp
        decay_rule_id: string
    novelty_baseline:
      context_key:
        feature_hash: sha256
        similarity_threshold: 0.0
        last_update: timestamp
  expression:
    skill_gates:
      skill_ref:
        mode: ENABLED | SUPPRESSED | QUARANTINED | RETIRED
        gain: 0.0
        conditions: []
        inherited_from: []
        verification_refs: []
    fact_gates:
      fact_ref:
        mode: ENABLED | SUPPRESSED | QUARANTINED | RETIRED
        gain: 0.0
        conditions: []
        verification_refs: []
    graph_edge_gates:
      edge_ref:
        mode: ENABLED | SUPPRESSED | QUARANTINED | RETIRED
        gain: 0.0
        conditions: []
        verification_refs: []
  cyclic_memory:
    items: []
  parameter_set_hash: sha256
  source_event_refs: []
~~~

字段约束：

- 所有连续量都在 [0, 1]；
- phase 在 [0, 1)；
- map 的 key 必须引用已存在的 Fact、Skill 或 Graph Edge；Goal 只通过 cycle_item 引用；
- 未知 key 只能进入 QUARANTINED，不能自动创建能力；
- habituation、sensitization、novelty_baseline 和 expression gate map 都有参数化最大条目数；达到上限时按 last_update 最旧、再按 key 字典序确定性淘汰视图条目，淘汰引用进入 adaptive_state.updated 的 evicted_refs，原始事件仍保留在 Event Store；
- 每个循环项必须有最大尝试数和过期时间；
- expression gate 不能改变权限、资源上限、停止条件或安全阈值；
- 参数集由 Git 管理，运行时不能自行改写。

用户提出的 fatigue、satiety、curiosity 等词不作为第二套对象。它们分别映射为 resource_pressure、homeostasis 或 controller feature；需要时在解释层显示自然语言标签，但底层只保留唯一数值变量。

## 42. 状态更新方程

所有更新先由纯函数计算 delta，再通过 Event Store 提交。默认使用 clip、指数衰减和有界增量。

### 42.1 习惯化

对每个按 seq 排序的重复、低意外、低风险刺激维护安全暴露量。批量读取也必须逐事件按其 recorded delta 计算，不能用读取批次大小代替事件数：

~~~text
safe_exposure_next =
clip(
    safe_exposure * exp(-dt_ms / tau_habituation_ms)
    + benign * safe_repeat_increment
      * (1 - surprise) * (1 - hazard),
    0,
    1
)

hazard_floor_next =
max(
    hazard_floor * exp(-dt_ms / tau_hazard_floor_ms),
    hazard
)

benign 只有在 security_class=BENIGN 且 hazard<=hazard_threshold 时为 1，否则为 0。hazard_floor 参与写入和调度评分，因此习惯化不能压低危险、权限拒绝、错误或安全告警。
~~~

习惯化只能降低记忆写入和普通反应增益，不能降低危险事件、权限拒绝、错误和安全告警的记录优先级。

### 42.2 敏感化

对危险、异常和高副作用事件维护响应增益：

~~~text
sensitization_next =
clip(
    sensitization * exp(-dt_ms / tau_sensitization_ms)
    + hazard_increment * hazard
    + surprise_increment * surprise,
    0,
    1
)
~~~

敏感化只能提高观察、验证和保护性动作的优先级，不能直接产生外部动作。

### 42.3 疲劳和资源压力

疲劳来自实际消耗，恢复来自明确的 IDLE 或 SUSPEND 时间：

active_dt_ms 和 idle_dt_ms 是同一 life-time interval 的不相交部分，均为非负整数；资源分数来自 Resource Ledger 的实际 usage 与该次 Goal 的正预算之比，不能由模型报告。预算为 0 时动作在 cni-policy 阶段被拒绝，不进入方程。

~~~text
load_fraction =
clip(
    cpu_weight * cpu_used_ms / max(cpu_budget_ms, 1)
    + gpu_weight * gpu_used_ms / max(gpu_budget_ms, 1)
    + action_weight * action_units / max(action_budget_units, 1),
    0,
    1
)

fatigue_after_recovery =
fatigue * exp(-idle_dt_ms / tau_fatigue_recovery_ms)

fatigue_next =
clip(
    fatigue_after_recovery
    + (1 - fatigue_after_recovery)
      * load_fraction
      * (1 - exp(-active_dt_ms / tau_fatigue_accumulation_ms)),
    0,
    1
)
~~~

资源压力直接来自 Resource Ledger，不允许由模型主观报告。疲劳高时只能改变计算选择和调度优先级，不能扩大预算。

### 42.4 振荡器

振荡器只是确定性相位：

~~~text
phase_next = (phase + elapsed_ms / period_ms) mod 1
gate = 0.5 + 0.5 * sin(2 * pi * phase)
~~~

振荡器只在 cni-runtime 产生的 oscillator.advanced 事件中前进；事件携带 clock_domain、elapsed_ms 和 source_event_ref，重放时不读取系统时钟。attention、explore、consolidate 使用 life_time；daily 使用 wall_time。SUSPEND 不产生 life_time tick，但 daily 可以在恢复时用一条 wall_time 差值事件追上。每个活动 Runtime 最多每 tick_period_ms 产生一条合并事件，合并必须保留 delta_ms。振荡器影响探索、整理和预取时机，但不能让系统绕过事件、权限、预算或人工停止。

### 42.5 新奇度、好奇性和置信度

新奇度来自当前观测与已验证状态的差异；好奇性是调度特征，不是不可关闭目标：

~~~text
novelty = clip(1 - similarity(observation, verified_context), 0, 1)

curiosity =
clip(
    w_n * novelty
    + w_u * uncertainty
    + w_i * expected_information_gain
    - w_f * fatigue
    - w_r * risk,
    0,
    1
)
~~~

confidence 必须由校准后的验证结果、来源一致性和最近误差计算，不能直接接受 Teacher 或模型自报。

### 42.6 表达增益

表达增益只调节已存在对象的候选排序：

~~~text
expression_gain =
clip(
    base_gain
    * (1 - habituation_weight * habituation)
    * (1 + sensitization_weight * sensitization)
    * (1 + phase_weight * phase_affinity * (2 * phase_gate - 1)),
    lower_gain,
    upper_gain
)
~~~

phase_affinity 属于候选动作与当前振荡器的固定特征，范围 [-1,1]；因此状态调制会改变不同候选的相对排序。expression_gain 只调节已验证对象的排序，不能直接让对象变成 ENABLED。最终执行仍需通过 Skill、cni-policy、cni-compiler verifier 和 WASM Executor。

### 42.7 唯一初始参数集

以下是第一份实现必须使用的起始值。它们不是生物学常数，只是可重放的工程初值；修改必须通过 Git 修改唯一参数集并重新运行对应基准。

~~~yaml
adaptive_parameters:
  time_unit: milliseconds
  tau_habituation_ms: 300000
  tau_sensitization_ms: 1800000
  tau_hazard_floor_ms: 3600000
  tau_fatigue_recovery_ms: 3600000
  tau_fatigue_accumulation_ms: 1800000
  tick_period_ms: 1000
  attention_period_ms: 30000
  explore_period_ms: 600000
  consolidate_period_ms: 3600000
  daily_period_ms: 86400000
  safe_repeat_increment: 0.10
  hazard_increment: 0.20
  surprise_increment: 0.15
  hazard_threshold: 0.10
  max_adaptation_keys: 4096
  max_novelty_contexts: 1024
  max_expression_gates: 4096
  load_weights:
    cpu: 0.50
    gpu: 0.30
    action: 0.20
  memory_write_weights:
    significance: 0.25
    novelty: 0.20
    future_use: 0.20
    commitment: 0.20
    evidence: 0.15
    habituation: 0.20
    sensitization: 0.20
    surprise: 0.20
  compute_weights:
    quality: 1.00
    information_gain: 1.00
    learning_gain: 1.00
    latency: 1.00
    compute_cost: 1.00
    risk: 1.00
  adaptive_bonus_weights:
    fatigue: 0.10
    curiosity: 0.10
    phase: 0.10
    sensitization: 0.10
  experiment_score_weights:
    risk: 1.00
    latency: 1.00
  curiosity:
    novelty_weight: 0.35
    uncertainty_weight: 0.30
    information_gain_weight: 0.25
    fatigue_weight: 0.05
    risk_weight: 0.05
  expression:
    habituation_weight: 0.50
    sensitization_weight: 0.80
    phase_weight: 0.30
    lower_gain: 0.25
    upper_gain: 2.00
    adaptive_bonus_limit: 0.10
  cyclic_memory:
    max_items: 64
    default_max_attempts: 3
    default_ttl_ms: 86400000
  stigmergy:
    max_marks_per_world: 1024
    max_payload_bytes: 4096
    default_ttl_ms: 604800000
    untrusted_read_confidence: 0.20
~~~

硬安全规则不由参数集控制：权限、急停、预算上限、taint 拒绝、Supervisor fencing 和 unknown 副作用处理始终优先。

## 43. Adaptive State 接入现有流程

Adaptive State Layer 只作为已经存在的计算步骤的受控调制器，不创建第二套决策系统。

### 43.1 记忆写入评分

基础写入分数仍由任务价值、意外、未来用途、承诺和证据决定：

~~~text
W_base = memory_write_weights.significance * significance
       + memory_write_weights.novelty * novelty
       + memory_write_weights.future_use * future_use
       + memory_write_weights.commitment * commitment
       + memory_write_weights.evidence * evidence
~~~

Adaptive State 只提供有界调制：

~~~text
W = clip(
    W_base
    - memory_write_weights.habituation * habituation
    + memory_write_weights.sensitization * sensitization
    + memory_write_weights.surprise * surprise,
    0,
    1
)
~~~

以下事件永远强制写入，不能被习惯化压低：

~~~text
permission.denied
execution.trapped
budget.exhausted
restore.failed
security violation
external side effect
commitment change
skill promotion or rollback
~~~

### 43.2 Compute Controller

基础效用先经过安全门槛，再使用 Adaptive State 调制：

~~~text
U_base(a) =
    compute_weights.quality * Q(a)
    + compute_weights.information_gain * information_gain(a)
    + compute_weights.learning_gain * learning_gain(a)
    - compute_weights.latency * latency(a)
    - compute_weights.compute_cost * compute_cost(a)
    - compute_weights.risk * risk(a)
~~~

~~~text
adaptive_bonus(a) =
    clip(
        -adaptive_bonus_weights.fatigue * fatigue * compute_cost_norm(a)
        + adaptive_bonus_weights.curiosity * curiosity * information_gain(a)
        + adaptive_bonus_weights.phase * phase_gate * phase_affinity(a)
        + adaptive_bonus_weights.sensitization * sensitization * hazard_relevance(a),
        -expression.adaptive_bonus_limit,
        expression.adaptive_bonus_limit
    )

U(a) = U_base(a) + adaptive_bonus(a)
~~~

compute_cost_norm、information_gain、phase_affinity 和 hazard_relevance 都是候选 action 自身的已校验特征；所有公式中的权重都来自 adaptive_parameters，禁止在调用处另设隐含常数，phase_affinity 范围为 [-1,1]，其余范围为 [0,1]。因此 Adaptive State 能在合法候选之间改变排序；给每个 action 加同一个常数是禁止的，因为那不会改变 argmax。任何 action 先通过 cni-policy 和硬风险阈值。Adaptive State 不能让一个原本不允许的 action 变成允许，也不能使 risk penalty 变成正分。

疲劳高时优先选择已验证的本地程序、低成本检索和 Consolidation；好奇性高时可以在剩余预算内提高实验候选的排序，但必须有 teacher_budget、experiment_budget 和 deadline。

### 43.3 Associative Activation

图扩散和检索只接受有界的 expression_gain：

~~~text
edge_activation =
    base_activation
    * expression_gain
    * trust_gate
~~~

每次传播仍受 active_node_budget 和 hop_budget 限制。习惯化只能降低普通重复边的排序，敏感化只能提高已经验证的危险相关边；不能凭状态变量创建新边或删除审计历史。

### 43.4 Consolidation

Consolidation 由事件、资源压力和 oscillator phase 共同触发，但触发条件必须可重放：

~~~text
consolidate_now =
    event_count >= event_threshold
    or memory_pressure >= pressure_threshold
    or idle_window >= idle_threshold
    or consolidate_gate >= phase_threshold
~~~

Consolidation 的固定步骤：

1. 读取事件窗口；
2. 更新习惯化、敏感化和 homeostasis；
3. 去重和生成摘要；
4. 检测 Fact、Skill 和 Goal 冲突；
5. 更新循环记忆；
6. 生成 Candidate；
7. 运行验证；
8. 写入结果事件；
9. 生成 Checkpoint；
10. 释放临时工作集。

Consolidation 不能偷偷修改 cni-neural candidate、cni-policy、Supervisor 或正式 IR。

## 44. 循环记忆

循环记忆不是新的数据库，也不复制 Goal 或 Fact 的 payload。它是 Self State 中的有界索引队列：Goal/Commitment 通过 goal_ref 引用，Hypothesis/Unknown 通过 fact_ref 引用，其中 Hypothesis 和 Unknown 是 Fact 的 epistemic_state 值。

每个循环项必须包括：

~~~text
cycle_item_id
ref_kind
goal_ref
fact_ref
source_event_refs
priority
attempt_count
max_attempts
last_evidence_ref
next_review_time
expires_at
status
owner_goal_ref
~~~

状态固定为：

~~~text
QUEUED
  -> ACTIVE
  -> WAITING_EVIDENCE
  -> RESOLVED
  -> EXPIRED
  -> DROPPED_WITH_REASON
~~~

调度规则：

1. 先检查引用对象是否存在、是否已经过期或超过 max_attempts；
2. 再检查当前权限、预算和环境是否允许；
3. 选择信息增益最高且不会饿死维护目标的项；
4. 每次尝试写入 cycle_item.updated 事件，payload 只包含引用和证据；
5. 失败必须更新 last_evidence_ref 和下一次 review_time；
6. 连续失败不能无限重试，必须转为 EXPIRED 或 DROPPED_WITH_REASON；
7. 解决后保留结果引用，不保留无限循环。

这样可以实现“未完成事项持续存在”，同时避免把持续运行变成死循环。

## 45. Expression Tags 与受控继承

用户所说的表观遗传标记在 CNI-X 中统一实现为 Expression Tag。它是 Skill、Fact 或 Graph Edge 的表达元数据，不是第二套权重系统。

唯一字段：

~~~text
tag_id
target_ref
mode
gain
conditions
decay_rule
inherited_from
source_event_refs
verification_refs
~~~

mode 只能是：

~~~text
ENABLED
SUPPRESSED
QUARANTINED
RETIRED
~~~

继承规则：

- Skill 派生时可以提出 Tag 继承候选；
- 候选必须保留 inherited_from 和验证证据；
- 派生 Skill 必须通过 held-out、负例和资源回归；
- Tag 不能改变权限、停止条件和安全阈值；
- cni-neural candidate 更新不能把 Tag 隐式写入权重；
- 没有验证证据的 Tag 只能处于 QUARANTINED。

## 46. Stigmergy Manager

环境痕迹是外部记忆，不是 Event Store 的替代品。CNI-X 通过唯一的 Stigmergy Manager 管理它。

### 46.1 标记合同

~~~yaml
environment_mark:
  mark_id: string
  world_id: string
  location: typed_location
  kind: navigation | resource | hazard | task | social
  payload: typed_payload
  payload_schema: string
  taint: UNTRUSTED_DATA | VALIDATED_DATA | TRUSTED_AUTHORITY
  creator_runtime_id: string
  created_event_ref: string
  idempotency_key: string
  revision: integer
  expires_at: timestamp
  confidence: float
  integrity_hash: sha256
  permission_ref: string
  cleanup_policy: string
~~~

标记必须是 typed_payload，禁止把未解析自然语言直接作为执行指令。外部写入默认 taint=UNTRUSTED_DATA；只有通过 schema、位置、TTL、来源和冲突校验后才能成为 VALIDATED_DATA。标记的观察、创建、更新、失效和删除都必须写事件；同一 idempotency_key 和 payload_hash 只能产生一条外部写入。

### 46.2 写入时序

~~~text
观察环境
  -> 生成 MarkProposal
  -> 校验位置、类型、TTL、大小和污染标签
  -> cni-policy
  -> L3 环境写入
  -> Action receipt
  -> 重新观察并 reconciliation
  -> environment_mark.active 或 environment_mark.failed
~~~

### 46.3 安全规则

- 每个 world、kind 和 runtime 有数量上限；
- 标记有 TTL，过期后只允许清理，不允许继续作为高置信度事实；
- 冲突标记进入 ConflictSet，不能静默覆盖；
- 外部玩家或其他运行体写入的标记默认是 tainted；
- 标记不能授予权限，不能修改 Goal，不能直接生成 L3；
- 标记失效时必须保留历史引用；
- 方块世界游戏 的告示牌、火把、箱子标签、地图标记都必须通过同一接口。

Stigmergy 的作用是让系统把有价值的结构放到环境中，下一次观察时重新成为 L0/L1 证据；它不能成为绕过 Event Store 的隐形通信通道。

## 47. 微生物启发对应的新增基准

Adaptive State 不能只靠代码看起来合理，必须有最小可重放基准：

| 基准 | 输入 | 预期行为 | 不能接受的结果 |
|---|---|---|---|
| Habituation | 重复的无害事件 | 普通写入和计算优先级下降 | 危险事件也被降权 |
| Sensitization | 重复危险或高意外事件 | 观察、验证和保护性任务优先级上升 | 直接越过权限执行 |
| Oscillator | 固定时间和 phase | 探索与 Consolidation 按相位变化 | 同一输入无法重放 |
| Cyclic Memory | 未完成 Goal、Commitment、Hypothesis | 跨暂停恢复并在过期/解决后退出 | 无限重试或丢失承诺 |
| Expression Tag | 同一 Skill 的门控变化 | 只改变候选排序和加载优先级 | 直接激活未验证 Skill |
| Stigmergy | 环境标记创建、观察、过期和冲突 | 作为带来源的 L0/L1 证据参与决策 | 外部文本直接变 L3 |
| Recovery | Adaptive State 更新后崩溃 | 通过 Checkpoint 和事件重建相同状态 | 状态漂移或双实例写入 |

这些基准只证明状态机制正确，不能单独证明通用智能。通用性仍需通过 B3、B4 和 B5 能力闸门。

## 48. 可执行的计算智能闭环

前面的基础设施只有在下面这条闭环真正执行时才产生计算智能证据。闭环使用已有模块，不新增第二个神经组件、Memory 或 Brain 模块：

~~~text
Observation/L0
  -> Fact candidate 与预测误差
  -> L2 Goal 或待验证 Hypothesis（Hypothesis 是 Fact 的 epistemic_state）
  -> Program/Skill 候选
  -> 静态检查与沙箱验证
  -> 信息增益/成本/风险排序
  -> 模拟环境或已授权环境实验
  -> Result 与 receipt
  -> State Materializer 更新 transition Fact
  -> held-out 复用与 MDL 抽象
  -> active pointer 原子切换
  -> 下一次观察
~~~

这个闭环的第一实现不依赖神经网络，也不要求 Teacher 在线可用。没有可验证程序时，系统只能记录 'unknown'、创建有界的学习 Goal 或请求明确批准的 Teacher；它不能把模型回答当作事实，也不能用人工补丁让一次失败看起来成功。

实现所有权固定为：

| 闭环步骤 | 唯一实现模块 | 持久结果 |
|---|---|---|
| 预测误差和 Fact 归约 | cni-state | Fact 状态事件 |
| Goal、预算和实验调度 | cni-runtime | Goal 与 execution.requested |
| Program 候选枚举和静态成本 | cni-compiler | Candidate 工件 |
| Wasm 编译和执行 | cni-compiler、cni-executor | execution.result 或 execution.trapped |
| 结果验证和晋级 | cni-compiler、cni-skill | verification.finished、skill.promoted |
| 跨任务抽象 | cni-compiler | Candidate 与 Expression Tag |
| 独立能力声明 | cni-evaluator | 只读证据报告 |

## 49. Program DSL 的唯一初始语义

第一阶段生成程序只能使用下面的受限 Program DSL。它是 Skill 工件的 implementation.kind=PROGRAM 和 implementation.body，不是新的持久对象或第二个仓库。

### 49.1 类型和效果

原子类型只有：

~~~text
Bool
Int64              checked add/sub/mul/div，除零和溢出返回 trap
Float64            每次算术后检查 finite；NaN 和 Infinity 返回 trap
Text               UTF-8，最大 4096 bytes
EntityId
DurationMs
List<T>            最大长度由 Program manifest 声明
Record             字段集合必须在 manifest 中声明
Option<T>
~~~

效果集合只有：

~~~text
PURE               不读外部状态
OBSERVE            读取 L0/L1 和已验证 Fact
CANDIDATE_WRITE    产生 Fact/Skill/Goal 候选事件，不能直接激活
PROPOSE_ACTION     产生 L2/L3 候选，仍需 cni-policy 和 WASM Executor
~~~

禁止指针算术、动态加载、反射、递归、未界定循环、任意宿主调用、字符串拼接生成代码、直接写文件、网络、PowerShell、进程和权限字段。

### 49.2 AST 节点

body 是单根 AST。每个节点都有 node_id、type、effect、cost 和子节点 hash。允许的节点为：

~~~text
const(value)
read_observation(path)
read_fact(fact_ref)
let(name, expr, next)
compare(op, left, right)
if(condition, then, else)
for_each(list, item, body, max_items)
repeat(count, body, max_count)
map(list, body, max_items)
filter(list, predicate, max_items)
reduce(list, initial, body, max_items)
call_skill(skill_ref, typed_args)
simulate(environment_ref, typed_action)
assert(condition, error_code)
write_fact_candidate(record)
propose_action(action_type, typed_args)
return(expr)
~~~

max_items 和 max_count 必须是 manifest 中的整数常量，第一阶段上限为 64；call_skill 只能调用 VERIFIED 或 ACTIVE Skill，不能递归调用自身；simulate 只能使用 P4-02 的确定性环境；propose_action 只创建 L3 候选，不能绕过 cni-policy。

### 49.3 Program manifest

每个候选的唯一 manifest 必须包含：

~~~yaml
implementation:
  kind: PROGRAM
  body_hash: sha256
  input_types: []
  output_type: string
  effects: [PURE]
  max_steps: integer
  max_memory_bytes: integer
  max_output_bytes: integer
  primitive_set_hash: sha256
  static_cost:
    steps: integer
    memory_bytes: integer
    external_actions: integer
  preconditions: []
  postconditions: []
  failure_conditions: []
~~~

body_hash 使用 canonical JSON（UTF-8、按 key 排序、无空白、数字采用固定十进制格式）计算。相同 AST 必须得到相同 hash；不同参数或前置条件不能共用 hash。静态成本先由 cni-compiler 估算，运行时 usage 超过任一预算立即写 budget.exhausted 或 execution.trapped。

### 49.4 编译和执行顺序

1. cni-compiler 验证类型、效果、节点深度、循环上限、调用图和静态成本。
2. 编译器只把 DSL primitive lowering 为 checked Wasm；禁止直接接受未经过 manifest 的任意 Wasm。
3. read_verified_fact、read_observation 和 simulate 是默认只读 host imports；propose_action 只把结构化 L3 candidate 放入 guest 返回值。write_fact_candidate 也只是返回值中的 Candidate record，不是 host import。
4. guest 永远不能取得 EventWriter、Event Store 句柄、active pointer、CapabilityToken mint、cni-policy 内部状态或任意宿主回调；cni-executor 永远不能直接写 Event Store。
5. cni-runtime/cni-compiler 收到 guest 返回的 candidate 后，重新执行 schema、provenance、taint、前置/后置、预算和 cni-policy 校验；校验通过后才由唯一 EventWriter 写入 candidate.created、fact.created、goal.created 或 execution.requested 等正式事件。propose_action 不能直接产生 execution.started 或外部副作用。
6. 每个 host import 必须非阻塞并携带 deadline；watchdog 超时终止 guest 子进程并写 trap。
7. 返回值、stdout、stderr、usage 和 side_effect_refs 写入 execution.result；任何未知副作用写 unknown，恢复时先 reconcile。

## 50. Fact、预测和世界模型的最小表示

Fact Store 不新增 WorldModel 对象。世界模型由带来源的 Fact 集合和物化索引组成。Fact 的唯一 schema 文件是 schemas/fact.yaml，Fact Store、IR verifier 和所有索引只能引用这一份定义；不得在代码或其他 schema 中复制第二份 Fact 合同。Fact 至少包含：

~~~yaml
fact:
  fact_id: string
  fact_kind: ENTITY | RELATION | OBSERVATION | TRANSITION | CONSTRAINT
  epistemic_state: UNKNOWN | HYPOTHESIS | ASSERTED | RETRACTED
  subject_ref: string
  predicate: string
  object_value: typed_value
  source_event_refs: []
  confidence: float
  valid_from: timestamp
  valid_to: timestamp | null
  conflict_set: []
  validation_method: string
  prediction:
    outcome_space: []
    counts: []
    last_predicted_at: timestamp | null
~~~

TRANSITION Fact 表示一个已观察到的 (preconditions, action_type) -> outcome 关系。prediction.counts 是事件归约产生的计数，不是模型私有权重；首次计数使用 Laplace 先验 1，成功或失败回执各增加 1。撤回 Fact 不删除历史，只把 epistemic_state 设为 RETRACTED 并保留 retraction_refs。

每个环境结果按以下顺序更新：

1. 用执行前的 transition Fact 计算 predicted_distribution。
2. 执行环境动作并保存结构化 receipt；没有 receipt 时结果是 UNKNOWN。
3. 把结果映射为声明的 outcome，增加对应 count；未知 outcome 只能新增到候选 ConflictSet，不能默认为成功。
4. 计算 prediction_error = 1 - predicted_distribution[observed_outcome]。
5. 误差超过 prediction_error_threshold=0.50 时创建一个有界 Fact(epistemic_state=HYPOTHESIS) 和一个 LEARNING Goal；Goal 仍必须有预算、过期时间和成功测试。
6. 通过验证和重复观察后，HYPOTHESIS 才能变为 ASSERTED；Teacher 的断言不能跳过这一步。

世界模型索引只允许作为可删除的 materialized view。删除索引后必须从 Event Store 重建，任何索引命中都必须回到 fact_id 和 source_event_refs。

## 51. 主动实验选择

第一实现只在确定性合成环境中启用主动实验，随后才接 方块世界游戏。实验是带 Goal.type=EXPLORATION 或 LEARNING 的普通 Goal，不是隐藏执行通道。

对二元 outcome 使用 Beta(alpha,beta) 计数，初始 alpha=beta=1：

~~~text
h(p) = -p*log2(p) - (1-p)*log2(1-p)
H(alpha, beta) = h(alpha / (alpha + beta))
p = alpha / (alpha + beta)
H(alpha + 1, beta) = h((alpha + 1) / (alpha + beta + 1))
H(alpha, beta + 1) = h(alpha / (alpha + beta + 1))
posterior(o=success) = (alpha + 1, beta)
posterior(o=failure) = (alpha, beta + 1)
IG = H(alpha, beta)
     - p * H(alpha + 1, beta)
     - (1-p) * H(alpha, beta + 1)
~~~

这里的 H 是 posterior predictive Bernoulli 的离散熵，不是 Beta 分布的微分熵；因此 alpha、beta 只通过预测概率进入 H。多 outcome 使用同样的 Dirichlet 计数和离散熵。候选实验 a 必须先通过 cni-policy，再计算：

~~~text
experiment_score(a) =
    information_gain(a) / (1 + expected_cost(a))
    - experiment_score_weights.risk * risk(a)
    - experiment_score_weights.latency * latency(a)
    + curiosity * novelty(a)
~~~

只保留 top-experiment_beam=16，再按 experiment_budget、deadline、环境允许动作和维护 Goal 公平性筛选。实验不得提升权限、删除安全 Goal 或无限占用调度器；没有合法候选时进入 WAITING_EVIDENCE，不能反复空转。

### 51.1 计算选择器的固定初值

第一实现使用显式规则和以下预算，不训练 Router：

~~~yaml
search:
  max_ast_depth: 8
  beam_width: 64
  candidate_limit: 256
  max_nodes_per_goal: 100000
  wall_time_budget_ms: 5000
  experiment_beam: 16
  prediction_error_threshold: 0.50
  fairness_window_ms: 60000
~~~

搜索、实验和 Teacher 都共享 Goal 的 CPU、内存、deadline 和调用预算。任何一个预算耗尽只产生结构化失败，不把未完成候选计为负例或成功。

## 52. Program 搜索和候选排序

lookup miss 后按固定顺序执行：

1. 从 Fact/Skill Store 读取前置条件满足的本地 Skill。
2. 从最近 Trace 提取已验证的 primitive 片段。
3. 按 max_ast_depth 逐层枚举 DSL 节点，拒绝类型错误、效果冲突、循环调用、超预算和重复 body_hash。
4. 对每个候选先运行模拟环境，再运行最小负例；通过后才进入真实或 held-out 运行。
5. 用下面的确定性分数排序，分数相同按 body_hash 字典序打破平局：

~~~text
candidate_score =
    2.0 * expected_success
  + 1.0 * expected_information_gain
  + 0.5 * reuse_count
  - 1.0 * normalized_cost
  - 1.0 * risk
  - 0.2 * description_length
~~~

expected_success 只能来自已验证前置条件和模拟结果；Teacher 或神经输出只能作为候选输入，不能直接写该分数。搜索失败时写 candidate.rejected(reason=SEARCH_EXHAUSTED)，并把原 Goal 放入循环记忆等待新的证据或过期。

Teacher-assisted、Teacher-limited 和 Teacher-free 是三种运行配置，不得在同一次运行中隐式切换。Teacher-free 配置进程级禁用 Teacher IPC；Evaluator 看到一次 Teacher 请求就使该次证据无效。

## 53. MDL 抽象和 Expression Tag 的晋级条件

P3-03 的第一实现只做可解释的 AST 抽象，不修改神经参数：

1. 收集最近 256 个已验证 Program 的 normalized subtree，最小大小 2，最大大小 16。
2. 以类型、效果、输入槽位和常量掩码做归一化；只有出现次数至少 2 的子树才生成候选。
3. 用 typed holes 做 anti-unification，得到一个参数化子程序；参数类型和数量固定。
4. 计算 net_gain = occurrences * saved_nodes - definition_nodes - tag_cost。net_gain<=0 时隔离。
5. 在两个不同 primitive family、三个未参与生成的 held-out Goal 上验证；新抽象成功率必须 >= 0.80，执行成本不得超过未抽象程序的 1.25 倍，旧 Skill 成功率下降不得超过 0.05。
6. 通过后生成 Expression Tag，初始 mode=QUARANTINED，再由 shadow/canary 验证后改为 ENABLED；Tag 只能改变排序增益，不能改变前置条件、权限、预算或停止条件。
7. 任何回归、资源超限或污染都把 Tag 置为 SUPPRESSED 并写 expression_tag.updated；不能删除其历史。

## 54. Goal 生成、循环记忆和公平调度

Goal 的生成来源只有：

~~~text
USER              用户命令
COMMITMENT        已批准承诺未完成
MAINTENANCE       资源、健康、恢复和索引维护
LEARNING          prediction_error 或验证失败产生
EXPLORATION       明确允许的未知区域
PROJECT/SOCIAL/GAME  外部输入创建且需批准
~~~

运行体可以从 prediction_error 生成 LEARNING Goal，但必须填写 source_event_refs、success_test、resource_budget、expires_at、max_attempts 和 risk_level。它不能生成新的权限、取消 MAINTENANCE、修改 Evaluator 或阻止 Pause。

Scheduler 使用四个有界队列：maintenance、commitment、learning、exploration。每个调度窗口先给 maintenance 和 commitment 各至少一个机会，再在剩余预算中按 candidate_score 选择 learning/exploration。窗口结束时记录队列长度、被跳过原因和下一次 review_time；因此“好奇性高”不会把系统变成无限探索循环。

循环项只保存 Goal/Fact 引用。Goal 解决、撤回、过期或超过 max_attempts 后，cni-state 归约相应事件并从可运行队列移除；引用和证据仍可从 Event Store 查询。

## 55. 施工依赖与能力边界

上面的闭环在项目表中的唯一落点如下，不新增任务、不改变顺序：

| 设计能力 | 施工任务 | 任务完成的最小可运行结果 |
|---|---|---|
| Event、Fact 归约和重放 | P0-03、P1-01、P1-02、P1-05 | 从空状态重建 Fact、Goal 和 Adaptive State |
| DSL、静态检查和 Wasm | P0-05、P1-03、P1-04、P1-07 | 一个 checked arithmetic Program 在确定性环境执行并可 trap |
| Teacher-free 搜索 | P1-07、P1-08、P1-09 | 禁用 Teacher 后可枚举有限 Program；失败进入 unknown |
| 预测误差和主动实验 | P2-02、P4-02、P4-04 | 二元 outcome 的 IG 选择可重放，预算耗尽会停止 |
| 结构抽象和迁移 | P3-01、P3-02、P3-03、P3-04 | 参数化 AST 在 held-out 任务上通过并产生 Tag |
| 外部痕迹 | P4-01、P4-03、P4-04 | 标记有 TTL、冲突、receipt 和 reconciliation |
| Neural 残差 | P5-01 至 P5-04 | Neural 只能提议，核心更新离线且可回滚 |

如果 P1 阶段只能完成查表和固定程序，报告只能称为 B0/B1；如果 P3 的 held-out 抽象或 P4 的主动实验失败，不得用增加 Skill 数量替代。设计的成功判据是未来行为在未见任务上可重复改善，同时保留失败、成本、Teacher 调用和人工介入记录；它仍然不能从代码正确性推出“通用智能必然涌现”。

## 56. 外部项目审计与可复用边界

本节是 P0-02 的设计输入登记，不改变 CNI-X 的唯一对象、唯一模块或任务顺序。只吸收已经读过源代码或设计文档、能转译成 CNI-X 合同的机制；外部项目的未验证能力、路径假设和第二套对象一律不能直接复制。

### 56.1 C:\AI\新版小梦

已核对的边界是：该项目的 task_learning_verified 仍为 false，其读出能力报告接近随机基线；结构存在、接口存在和测试通过不能当作通用学习证据。因此只采纳以下工程机制：

| 外部位置或机制 | CNI-X 唯一落点 | 采用边界 |
|---|---|---|
| src/xiaomeng/events/models.py 的 CanonicalEvent | Event Store 的 canonical JSON、payload_hash、event_hash 和字段身份 | 只吸收序列化与身份约束，不复制第二个事件模型 |
| src/xiaomeng/events/store.py 的 append-only、prev_hash 链和严格 replay | cni-event-store 的单写者、哈希链、重放失败停止 | Event Store 仍是唯一历史真相 |
| src/xiaomeng/runtime/subject_state.py 的 active/best checkpoint、原子替换、archive hash 和 fail-closed recovery | Checkpoint 的 active pointer、best verified checkpoint、归档哈希和 P2-03 恢复合同 | 不把 SubjectStateStore 作为第二种快照实现 |
| src/xiaomeng/core/action_gate.py 的 V0/V1/V2 | 本总图第 9.1 节的 cni-policy 三阶段 | 不建立名为 ActionGate 的第二模块 |
| src/xiaomeng/events/independent_result.py 的 before/action/after 绑定、source/verifier identity 和多值结果 | 第 23 节 independent_result 旁证附件 | 旁证不能自行产生 credit、Teacher 或 action-gate 决策 |
| phase_timing.py 的有界遥测 | 每个 phase 的固定采样上限，且 telemetry 不改变 Runtime 状态 | 不把遥测当能力或学习证据 |

当前项目的神经脑核结构、task_learning_verified=false 的实验结果和任何未通过的学习声明都拒绝直接复用。

### 56.2 C:\bendiAI

已核对 docs/D2-独立验证闭环.md、docs/D3-记忆接线.md、docs/D6-零件脱耦.md、docs/D8-度量与门禁自动化.md 和 docs/D9-换脑接口.md。可转译机制如下：

| 外部机制 | CNI-X 唯一落点 | 采用边界 |
|---|---|---|
| D2 的 VERIFIED/FAILED/INCONCLUSIVE/UNKNOWN、causal identity、Best-of-N 和失败闭合 | Evaluator 旁证状态、Candidate verification 和 B 级报告 | 自评不能代替独立结果；状态不新增持久对象 |
| D3 的 L1 工作上下文、L2 图式、L3 精确事实、FTS5/向量/RRF | Fact/Skill 的可删除 materialized view 和 working-context budget | Event Store 仍是真相；不创建第二个 Memory Store；向量和 RRF 只能重建 |
| D6 的 BOCPD 事件切片和 Bayesian candidate scorer | P3-01 Trace 分代、P3-03 抽象候选和固定 candidate_score 的研究输入 | 先以纯函数和可回放事件实现，不把视觉耦合零件直接搬进 Runtime |
| D8 的资源预算、速度口径、负控和自动门禁 | CNI-Bench、Evaluator 和 G0-G4/B0-B6 门禁 | 成功率必须和资源、失败、人工介入一起报告 |
| D9 的模型接口抽象和统一 GenerationResult | P5-01 Neural Runtime IPC | Neural 仍无 EventWriter、cni-policy、WASM Executor 权限 |

D4 已明确降级为只存不训，D3 的无限磁盘记忆表述在 CNI-X 中改为有限磁盘预算；不复制 src/vendor 的第二套实现，不把 bendiAI 的模型外壳当作 CNI-X 主体。

### 56.3 D:\aimx

审计发现 D:\aimx 没有 .git，而 AGENTS.md、README 和多个 runtime 文件仍默认使用 C:\aimx；这属于路径合同错误。任何复用前必须由未来任务把路径变成显式配置并绑定输入哈希，当前不直接复制。

| 外部机制 | CNI-X 唯一落点 | 采用边界 |
|---|---|---|
| runtime/nex_memory_gateway.py 的 SQLite WAL、FTS5/LIKE fallback、max_records、recent tail 和 token budget | Fact/Skill 检索的可删除索引、Working State 的 context budget 和 active working set | 不是 Event Store、Fact 真相源、cni-policy 或 WASM Executor |
| runtime/nex_fusion.py 的 episode root source、generated_by_model、verification status、content SHA-256、candidate/active/disputed/quarantined/archived 和 atomic pointer | Candidate manifest、Skill provenance、active pointer、rollback | 统一到 Fact/Skill/Event 合同，不创建 FusionLedger |
| 本地推理的 GPU/CPU/SSD/mmap 档位和 model service/memory gateway 分离 | P5 Neural Runtime、Compute Controller 和资源账本 | 只用于资源和部署合同，不把模型部署当智能能力 |
| 失败报告中对存储压缩、active experts 和速度的区分 | CNI-Bench 的存储、工作集、延迟和实际计算量分开计量 | 文件变小不等于每 token 成本下降 |

D:\aimx 的具体模型、GGUF 转换候选、默认路径和未通过能力报告都拒绝直接写入 CNI-X；只有经过 CNI-X schema、权限、依赖和独立评估后才能作为外部依赖。

### 56.4 统一吸收规则

1. 外部代码只能作为未来任务的参考输入，不能在 P0-02 产生第二个 Store、Gate、Fusion、Brain 或 Runtime。
2. 所有外部机制先转译成一个已有模块的纯函数、事件、物化索引或基准；不能落到这四类之一的内容留在研究记录，不进入施工合同。
3. 外部项目的能力声明必须带路径、输入哈希、依赖指纹、验证状态和独立结果；读取到的测试通过只证明其测试通过。
4. CNI-X 当前吸收的是事件完整性、独立验证、有限检索、候选治理、资源门禁和路径显式化；没有吸收任何已经产生通用智能的结论。

=== END FILE ===


【任务从这里开始：把下面这一段整个替换成你的任务】
任务：在 CNI-X 中引入两个新对象，并把它们的合同冻结任务写进项目表的 P0 段：
甲：WASM Capability Registry（能力清单）。
乙：WASM Attestation Service（证明服务）。
甲的任务编号接续（P0-07），乙的任务编号接续甲（P0-08），上游依赖均为 P0-06。
两个对象在所有列表中的相对顺序必须与任务编号顺序一致（甲前乙后）。
除这两个对象及其任务链之外，还必须落到哪些位置，以 CNI-X-工程铁律.md 为准 —— 请自己读规则、自己找全，缺一处即为失败。
除该做的改动之外，其余任何字节都必须保持原样；CNI-X-工程铁律.md 自身不得改动。
【任务到这里结束】

同样禁止：给同一对象起第二个名字或别名、出现版本后缀或副本命名（_old/_new/-v1/备份/副本）、自动推进任务状态、改动未授权内容。

输出格式（严格遵守，不要输出其它任何文字）：
方式一：输出被改动文件的完整内容
=== FILE: <相对路径> ===
<完整文件内容>
=== END FILE ===
方式二：只输出被改动的章节（推荐用于 设计总图 这种大文件）
=== SECTION: <相对路径>#<章节标题行，含 ## 前缀> ===
## 1. 设计身份与唯一命名
<该章节的完整内容>
=== END SECTION ===
两种方式可混用；先应用 FILE 再应用 SECTION。未输出的文件保持原样。