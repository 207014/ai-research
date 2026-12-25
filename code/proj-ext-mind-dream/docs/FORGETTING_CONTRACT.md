> **历史档案 · 非现行入口。** 历史遗忘与压缩细则合同，供查原语义、依赖与回归边界；不是现行运行入口。 唯一现行入口：[README.md](../README.md)。

# 遗忘计划、压缩与回滚契约

现行合同更新：2026-11-07；旧核对基线98b1c7939870e3095f4a48c7964c7328f60bd8b7仅对应历史范围。本文件规定有限接口的含义，并明确当前实现范围；理论要求见 THEORY.md、SEED_CORE_SPEC 第 5 节，总纲记忆红线见 PROJECT_CHARTER 第 12 节。

## 1. 理论要求和当前范围

无损记忆重编码必须保持所声明的未来目标/继续语义；丢失证据时扩大相容历史集合，失效的证书不能继续使用。当前一步分布相同、计数很低或程序当前权重为零，都不单独证明对所有未来任务无影响。

无自定义experience_program时，experience.py 的视图、别名、统计、程序集合与 stream 是宿主定义的有限出生表示；Core可以用同一VM程序和私有memory替换预测、更新与存储。阈值和计数是局部准入/记账规则；不是 Core 自己学出的遗忘算法，也不是完整 Γ 运输证明。program 和 stream 可能影响以后的预测或学习，不能统称为“非语义残留”。

## 2. 计划接口

_plan_forgetting(candidates, needed, policy) 只制定计划，不修改学习状态。候选按局部 value 排序；entry[1] 是调用方提供的不透明完整身份。needed 为整数时要求足量批准，为 None 时收集全部批准。

| 返回状态 | 条件 | 含义 |
|---|---|---|
| no_rule | policy 非字典或 policy.get("_memory") 为 None | 当前种子准入路径；返回已准入候选中的前 needed 项，或全部 |
| ok | 所有批次都合法，且满足 needed（若指定） | 按返回的 approved 身份列表处理 |
| failed | 回调异常、返回 None、类型/长度错误或含非布尔值 | approved 清空；任何先前批次的批准也不执行 |
| insufficient | 审完全部候选后批准数少于整数 needed | 保留计划诊断，调用者不得为凑数删除被否决项 |

每批最多 MEMORY_DECISIONS=16 项，全部批次审完；前面否决不阻断后面的审查。合法返回为同长度 list 或 tuple，每项必须是 Python True/False，不能用 0/1 或其他真值对象冒充。

这里要区分“没有回调”和“回调执行后返回 None”。前者为 no_rule，后者为 failed。正常 Core._observation_policy 只有在 memory_decider 返回 callable 时才安装 _memory。直接传入 {"_memory": None} 表示no_rule；视图键、程序、旧buffer和stream统一消费同一份计划，不再按键是否存在另开删除路径。

## 3. 身份和批准语义

compact_state 的全局身份含候选类型、mode、signature、view或列表位置。_plan_forgetting 原样返回完整身份；相同raw_key位于不同view时不能相互覆盖，列表删除按对应原对象处理。

_observe 的 max_keys 检查在单个 view 内进行，局部 raw_key 足够定位。批准数不足或计划失败时抛 MemoryError；公共 observe/observe_bounded 按各自事务边界回滚。

当前 Core.memory_decider 把 VM 的 mem.i.keep 数值转换为布尔：小于 0 否决，大于等于 0 批准。**当前适配器对缺失或不可解析的 mem.i.keep 默认批准**；VM 异常或未 Done 才返回 None 使计划失败。因此，“计划只消费布尔批准”是当前行为，“每项批准必有一个显式有效的 VM 输出”尚不是当前实现保证。不能靠文档宣称后者已经成立；若收紧这条语义，须同时修改适配器、规范与对应验证。

## 4. compact_state 是原地操作，不是事务

实际次序：

1. 已在预算内则返回met=True；否则先合并精确等价上下文。
2. 视图键、非零质量程序、旧buffer和stream都进入统一候选池。统计按局部信息价值排序，有信息不等于永远不可忘。
3. 同一Core规则审查完整身份。规则失败不执行任何计划删除，明确否决的对象不换路径删除。
4. 按批准顺序释放，达到预算即停；释放概率质量回unknown，记录forgetting、lossy_forgetting和context_dropped。删除代表键同步删除指向它的aliases。
5. 真实结构残留或Core否决导致无法满足时，报告met=False。自定义经验程序和私有memory不由宿主擅改，须由Core程序组织或改写。

**met=False 不等于 state 未变化。** 步骤 2 的合并、步骤 5 已批准的删除都可能已经发生；compact_state 自己不恢复旧状态。needed=None 的正常调用也不会因“预算还不够”产生计划层 insufficient，预算不足由 compact_state 的 met 表示。

**决策失败闭合**是“不在失败后偷偷换另一条删除路径”；**观察事务原子性**由外围备份/回滚提供。这两个保证不能混成一句“所有 compact 失败都无任何变更”。

## 5. 公共观察的事务边界

| 入口 | 成功语义 | 失败语义 |
|---|---|---|
| observe | 普通一次观察；不承诺字节预算 | 在最早状态变异前 deepcopy；捕获 MemoryError、ValueError、KeyError、IndexError、OverflowError、TypeError 后恢复完整 state，再抛原异常 |
| observe_bounded | 观察、recent_bits 和压缩在同一事务；OBSERVED 时已满足预算 | met=False 或上述列出的域内异常时恢复 pre-observation state，返回 MEMORY_BUDGET_EXCEEDED |
| observe_evaluation（有预算） | 复用 observe_bounded，recent_bits 不再二次追加 | 被拒观察不留下新 recent_bits |
| observe_evaluation（无预算） | observe统一追加近期损失，不重复追加 | observe 所列异常先回滚再抛；不声称整个包装函数对任意进程/分配异常均原子 |
| observe_data（有预算） | 每 DATA_CHECK_EVERY 个符号检查一个批次 | 压缩 met=False 时回到上次通过预算的批次点，标明未保留项；不能外推为任意异常下整个输入块都回滚 |

未知 mode 当前按 _ensure_mode 创建。不能为了让错误夹具通过，把“未知 mode 必须 ValueError”写成既有合同。普通观察也不捕获 KeyboardInterrupt、SystemExit 或所有 Exception；进程故障后的持久恢复是 Runtime/Checkpoint 的另一层合同。

退回旧 state 不等于撤销已发生的器官输入；received、attempted、learned、deferred 与实际事件分别如实报告。压缩尝试的 evicted 诊断若已回滚，不得当作最终提交的删除数量。

## 6. 有限核验要求

受影响修改检查相应路径一次，不要求每次全量回归：

- 17 项以上候选分批全部审查；后批失败不能执行前批批准。
- 相同 raw_key 的不同 view 只能删除获准的完整身份。
- max_keys 不足或规则失败时，公共 observe 的完整状态恢复。
- observe_bounded 拒绝时包括 mode、alphabet、权重、计数、buffer、recent_bits 的完整恢复；成功时字节数满足预算。
- 有 Core 回调时，即使 approved key 不够节省空间，也不能转删未审查 program/stream。
- 对 compact_state 的断言按原地语义写；不能借外围回滚测试宣称底层没有发生合并。
- 合并时分布精确相等不意味着后续学习不分叉；任何未来价值等价声明另给证明。

已存在的源码测试和回执只证明各自实际覆盖的情况。同一Core的可替换经验程序与私有存储已接入真实观察；这不宣布主体已自主发明更优组织、完整未来等价或一般遗忘证书。

## 7. 真实结果与批处理

数值通道字典使用action.channel观察真实标量，通道身份只作为统一数值特征；非数值结构用规范字节编码，原字节结果保留原语义。不按器官名字补智能分支。整组通道观察一次备份、一次压缩；原始字节批次复用已有外围事务，避免每个字节再复制整模型。

自定义程序phase区分只读预测与实际观察；观察允许只写私有memory而不输出p.*。非法概率或未完成VM如实返回EXPERIENCE_PROGRAM_FAILED，不退回另一套统计学习器。合法零概率产生的无限log loss以字符串inf保存，不能因JSON拒绝Infinity把真实学习回滚。
