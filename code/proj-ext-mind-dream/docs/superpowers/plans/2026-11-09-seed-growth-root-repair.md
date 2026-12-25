> **历史档案 · 非现行入口。** 历史施工计划，取消其作为代理执行入口的作用；下文任务编号和命令仅供考据。 唯一现行入口：[README.md](../../../README.md)。

# SeedCore 学习与生长整链根修：实施方案

> 面向接手实施者：按本文任务顺序执行。需要工作流辅助时使用 superpowers:executing-plans；不因技能模板新增审批、反复测试或另建工作树。用户关于代码推理优先、单主体、禁止封堵成长的要求优先。实施状态与实际验收记录在 work/growth_contract_repair/20261109/IMPLEMENTATION.json，完成项按真实回执勾选。

实施说明：本文保留制定方案时的接口清单、输入和推导；其中“当前尚不存在”描述制定时状态。T00至T10已实施并完成相关验收：首轮351项中340通过、11失败，失败夹具修正后两次窄验收分别11通过和8通过，首轮11项失败全部有通过回执。没有重跑整套或全项目。准确范围、主体保持、性能和提交身份见work/growth_contract_repair/20261109/RESULT.md及IMPLEMENTATION.json。

**Goal：** 修复接口、参数身份、候选生成、无效试用和运行成本的真实缺陷，使同一主体能在既有学习、生长和试用路径中继续改变；不把工程验收冒充已经学会字节、语言或通用智能。

**Architecture：** 保留 SeedCore、SeedRuntime、统一器官、同经历试用、出生数值学习和任意字节提案。修复发生在既有模块内部；增加一个参数地址表、一套共享调用输入描述和有限候选构造函数，不新增智能主体、优化器、专家或外部答案模块。

**Tech Stack：** 项目现有 Python、pytest、PowerShell、标准库；沿用项目解释器，不安装新依赖。

**Spec：** `D:/幻梦/AGENTS.md`、`docs/PROJECT_CHARTER.md`、`docs/SEED_CORE_SPEC.md` §16、§17、§23、§24，以及 `work/byte_learning/byte-copy-batch-004/DEEP_CAUSAL_AUDIT.md`。

## 0. 读完本节才开始；不得自行替换的决策

### 0.1 当前事实基线

| 项目 | 已读取的实际值 |
|---|---|
| 根目录 | `D:/幻梦` |
| HEAD | `3703fff3a5f5d0aab27c1394722a1318ba4f4472` |
| 唯一正式主体 | `D:/幻梦/work/character_subject` |
| 正式终点 | step=7920，sequence=23072，18节点，28边 |
| Core摘要 | `fbcdeeace26e8a5e261bdb2a951e93f41244df7336daf061eef5e67a6ee0cd89` |
| 搜索游标/改写数 | 1885 / 469 |
| 剩余额度 | `28197759/262144`，本计划不增加额度 |
| 已完成课程 | byte-copy-batch-004，64题，7856→7920，0题完整正确 |
| 当前活动试用 | 7919开始，observation_effects[evaluation][evaluation]→−1.75，已收1/2反馈 |
| 当前学习器 | 读取error.read.bit.0，emit set.67，再halt |
| 当前经验程序 | 读取feat.write.bit.2到r1，输出r0到p.0，再halt |
| 当前记忆规则 | 读取mem.0.deviation，向全部记忆接口输出该值 |
| 三份已有混合WIP | docs/FILE_INDEX.md、docs/LEARNING_CURRICULUM.md、docs/STATUS.md |

这些数是本方案的审计基线。开始实施时只读一次Git状态和正式终点；若已被别的工作推进，重新取得变化的实际字段并更新实施回执，不能覆盖别人的状态使其重新符合此表。

### 0.2 硬约束

1. 本请求交付详细方案；**写出方案不等于授权新训练批次**。后续“按方案实施”完成工程工作；启动额外正式课程仍应有明确训练指令及课程数量/预算。
2. 不重建、不清空、不回滚正式主体，不手改学习率、探索率、权重、节点数、程序、游标；不删除既有生活记录。旧程序的替换只能由核心提出并走已有真实试用。
3. 不使用正确答案、A/B字节值、课程得分目标构造核心策略；教师仍只给输入和真实事后评分。
4. 不关闭search、经验学习、记忆、探索、节点程序、普通梯度或严格证明入口；不在模拟中静默跳过proof_frontier。
5. 不添加固定最低试用数、统计通过闸门、惩罚中性变化或“必须先证明能力”的训练门槛。保留合法中性试用的原有处理。
6. 不把完整冻结考试当主体能力。工程测试使用测试夹具；后续能力记录继续使用真实在线动作和评分。
7. 不修改原始理论档案。只有本文明确列出的工程语义变化写进规范。
8. 不改动与本计划无关的API，不创建core_v2、不拆整个项目、不另建工作树。
9. 每项先完成代码推理与实现；相关变更集中后跑一次指定检查。已通过且前提未变不重跑；只对实际失败涉及范围补跑。
10. 已有三个WIP文件不得整体覆盖、回退或代提交。本轮新文档独立提交；需要并入状态页时使用局部增量并逐块核对。

### 0.3 不能混淆的两种完成

**工程完成：** 输入名一致、参数身份稳定、候选有效性和有限搜索顺序符合本方案、日志准确、旧主体可恢复、没有人为关闭目标机制。

**当前坏程序被替换并产生能力改善：** 需要正式主体之后自己实际提案、试用和学习。不能在方案里预写它一定保留哪个候选或第几题学会。本计划给出确定的候选生成方法和验收，不允许实施者用手动安装程序伪造这一步。

因此D01/D02/D09不能用“加载时把旧程序删掉”“直接把set.67修好”“退回以前快照”处理。它们的工程根修是修正生成、作用域与替代路径；现存程序的后续结果按真实回执记录。

## 1. 问题到任务的完整对应

| 审计项 | 本方案处理 | 任务 |
|---|---|---|
| D01 经验程序常零且不更新 | 保留显式替换语义；局部寄存器/输入修正、已有出生程序复位作为自然候选；不暗中开启第二学习器 | T02、T04、T10 |
| D02 记忆规则跨作用域读不到输入 | 增加真实调用标识；候选按作用域生成，已有程序可自然提出作用域包装 | T02、T04 |
| D03 经验输入前缀错位 | 实际输入构造与候选词表共用函数 | T02 |
| D04 混合误差驱动闲置容量 | 混合recent_bits仅作旧诊断；不再由其占用优先提案通道 | T03、T05 |
| D05 机会集中到经验配置 | 独立轮转结构族；奇数非法字节机会用于局部程序变异 | T03 |
| D06 程序枚举受参数数量和长度阻塞 | 地址、流、长度、指令内容采用配对枚举；加现存程序局部变异 | T03、T04 |
| D07 单字节proposal无效 | 新增完整JSON操作编译为多字节输出的通用候选；不在正式主体灌答案 | T04 |
| D08 图变化令set.i改写错对象 | 稳定参数地址表，删除位置不复用，所有读写入口共用 | T01 |
| D09 评分调用误用感觉误差 | 提供真实target.present标识；新学习候选带相应作用域，旧程序通过自然候选改善 | T02、T04 |
| D10 提案抽中闲置输入参数 | 新结果通道不伪装成输入；候选域用当前真实输入，旧闲置数值原位保留 | T05 |
| D11 正确动作排序仍差 | 保留已推导成立的梯度；补准确诊断，不擅自换损失或给位级答案 | T08、T10 |
| D12 隐藏饱和/保持节点 | 不伪造导数、不重置节点；保留通用参数/程序/图候选机会，记录当前限制 | T03、T08 |
| D13 试用被相同探索覆盖 | 记录新旧实际选择来源和覆盖情况；不删样本、不冻结、不自动延长 | T06 |
| D14 来源标签错、40%与晋级条件 | 修正来源标签；保留全部实际成绩和原晋级标准，探索率交核心已有改写机制 | T06、T07 |
| D15 经验记忆未直接进入当前选择 | 保持可读取的完整上下文；新短码包含recall/context_size；不加旁路评分器 | T04、T08 |
| D16 重复VM输入准备及执行 | 单次选择内复用经静态读集证明相同的纯规则输出；证明路径保持原执行 | T09 |
| D17 新节点不继承技能 | 明确add_node语义；不擅自改成split_node或复制技能，地址迁移必须先完成 | T01、T08 |
| D18 本轮新增：扩容1024又截回512 | 删除二次隐藏截断，采用唯一合法范围；同值候选不安装试用 | T05 |

**D18代码依据：** core._prioritize_experience_rewrites允许buffer_size扩到1024；rewrite_candidate的experience分支随后执行`min(512, model['buffer_size'])`。这不是预测或猜测，是当前两个分支不一致。

## 2. 文件边界与唯一接口清单

本方案中的下列新接口**当前尚不存在**；实施者必须按此命名新增，不能假装现成API已经能调用。

| 文件 | 改动职责 |
|---|---|
| mind_seed/core.py | 稳定参数地址、调用输入、候选调度/局部变异、结果通道注册、来源诊断、纯规则缓存 |
| mind_seed/experience.py | 经验程序输入的唯一构造、实际特征名记录、容量范围的唯一声明 |
| mind_seed/runtime.py | 试用选择来源与覆盖记录、无实际变化候选的结算；不改真实反馈公式 |
| mind_seed/future.py | 需要新参数数据的迁移/快照保真；不改变证明前沿与认证标准 |
| mind_seed/machine.py | 只增加只读的in_proof_context()查询；本轮不改_step指令语义 |
| scripts/teach.py | 选择来源分类共用函数、真实成绩诊断；不改actual_score或ready门槛 |
| tests/test_growth_contract_repair.py | 新增，集中放本方案跨环节缺陷测试 |
| tests/test_growth_parameters.py、test_growth_generation.py、test_growth_experience_inputs.py | 按子代理职责拆分的稳定地址、生成和经验输入回归，与跨模块文件一次联合运行 |
| tests/test_core_learning_paths.py | 更新明确变化的枚举公式断言；保留能力边界断言 |
| tests/test_learning_growth_repair.py、test_adaptive_rewrite_proposal.py、test_feedback_changes_candidates.py、test_rewrite_sustained_improvement.py、test_full_growth_loop.py | 更新直接受撤销旧adaptive抢占/旧枚举公式影响的断言，保留真实学习、恢复、费用和证据边界 |
| tests/test_open_growth_runtime.py | 同分/探索覆盖/无重复反馈相关断言 |
| tests/test_teaching.py | 真实成绩与来源报告断言 |
| tests/test_future.py | 正动作测试目标明确读取actions对象中的motor，避免将新增来源诊断同名键计成实际动作；原证明路径、量子与证书期望保留 |
| docs/SEED_CORE_SPEC.md | 本计划生效后的单一规则说明；旧说法标历史，不相互矛盾 |
| docs/THEORY_ALIGNMENT_PLAN.md | 工程完成与能力待形成分开；修正旧“任务同分再比损失”陈述 |

不得另建planner、memory-agent、repair-agent、policy-v2或备用学习引擎。

新增接口固定为：

```python
# core.py，以下类型可使用普通list/dict，不引入额外基类
def _parameter_descriptors(self) -> list[list]: ...
def _ensure_parameter_layout(self) -> None: ...
def _parameter_bindings(self) -> list: ...  # 每项是(container, key)或None
def _parameter_inputs(self) -> dict: ...
def _write_parameter_slot(self, slot: int, value: float) -> bool: ...
def _remap_parameter_layout(self, operation: dict) -> None: ...
def _program_call_inputs(self, role: str, values: dict) -> dict: ...  # 角色标识合并，见T02.5
def _ensure_output_channel(self, channel: str) -> None: ...  # 存储行补齐，见T05.1
def _local_program_rewrite(self, ordinal: int): ...
def _structured_rewrite(self, ordinal: int): ...
def _short_program_rewrite(self, ordinal: int): ...

# experience.py
def program_inputs(state, mode, features, *, target=-1, phase=0, policy=None) -> dict: ...
def observed_program_input_names(state) -> list[str]: ...

# machine.py
def in_proof_context() -> bool: ...

# scripts/teach.py
def selection_origin(selection: dict) -> dict: ...
```

这里的省略号仅表示接口声明，下面任务逐项规定实际算法；不能把这些空函数当交付。

## T00 — 建立本次实施记录，不动主体

**文件：** 创建 `work/growth_contract_repair/20261109/IMPLEMENTATION.json`；本方案文件已存在。

- [x] 只读一次`git status --short`、`git rev-parse HEAD`，记录启动源码和三个WIP文件的SHA256。
- [x] 读取现有本批终点证据；只有正式目录已变化时才重新读取checkpoint+journal。记录step、sequence、digest、余额、活动试用、未结算动作数。
- [x] IMPLEMENTATION字段固定：schema=1、base_head、started_at、subject、baseline、wip_hashes、tasks、checks、production_changed=false、training_started=false。tasks初始T01至T10均pending。
- [x] 后续每项完成只修改本次记录；历史回执和批次004结果原样保存。

**完成条件：** 实施者知道当前边界和并行WIP归属；没有创建新主体、没有训练、没有改变余额。

## T01 — 稳定参数地址，先于任何生长规则调整

**修改：** core.py 的初始化、_state_view、from_state_dict、_parameters所有调用点、bind_channels、add_result_channel、rewrite_candidate；future.py中的相关迁移仅补新字段保真。

### T01.1 存储格式

新增可选Core字段`parameter_layout`，为列表。每个位置就是永久的数字参数地址；元素是语义路径，删除后的元素为null。旧快照缺字段时，内部为None，_state_view继续省略字段，**仅加载不能改变旧存档摘要**。

__init__先设parameter_layout=None。第一次input_weights和prediction_weights都为空的出生绑定只建立初始投影，结束仍保持None，不把“只有节点/边、尚无通道”的中间顺序冻结成初始地址。之后任何已存在投影上的结构/通道增量才执行T01.2。from_state_dict最后明确按存档字段赋值，不能意外沿用构造器产生的中间布局。

路径格式精确定义如下：

```json
["prediction_bias", "channel"]
["input_weights", "channel", 2]
["prediction_weights", "channel", 2]
["observation_effects", "channel", "source"]
["action_effects", "channel", "action"]
["conditional_effects", "channel", "action", 2]
["nodes", 2, "bias"]
["edges", 0, 1, "weight"]
```

节点坐标是当前列表位置，由明确图操作同步变换；边用当前source/target定位，不能用edges列表序号。表的位置保持不动，路径里的坐标在删除节点时变换。删除后的slot永不分配给新参数。

### T01.2 构造与更新算法

1. `_parameter_descriptors()`严格复现旧_parameters顺序：prediction_bias排序；input_weights/prediction_weights按通道排序后节点序；observation_effects/action_effects按双键排序；conditional_effects按通道、动作、节点序；节点bias按节点序；边weight按现有边列表顺序。
2. `_ensure_parameter_layout()`：None时先设为上述描述列表；已有表时保留所有已有位置，把描述列表中尚未出现的活参数按描述列表顺序追加。不得排序整个表，不得回收null位置。
3. 改变布局的操作必须**在改变数组之前**ensure一次；修改数组后先remap，再ensure追加新增项。
4. add_node：原路径全部不动；新增向量元素、节点bias追加到表尾。
5. delete_node(k)：所有指向节点k的路径置null；指向大于k的节点路径坐标减1；边端点同样更新，涉及k的边路径置null。
6. disconnect(s,t)：对应边路径置null；connect(s,t)：追加新路径，即使同端点的旧边曾存在也使用新slot。
7. 绑定新通道/动作：原slot不动，新参数追加。纯重新绑定已有项不得制造重复slot。
8. 多操作提案严格按operations顺序逐项执行上述步骤；不能只在整批最后按数量猜迁移。

### T01.3 读写语义

- `_parameter_bindings()`按layout顺序解析；null返回None。旧布局未物化时按原描述直接返回活绑定。
- `_parameter_inputs()`提供`parameter.i`及`parameter.present.i`。活slot读真实值且present=1；退休slot读0且present=0。
- `_write_parameter_slot(i,v)`：越界仍是现有非法写；活slot按现有weight_limit裁剪后写；退休slot返回False且不写任何对象。退休地址是已删除坐标，不允许悄悄改指另一条参数。True表示确有活对象可写。
- _learn_values先计算出生梯度，再处理自改set输出的原有次序不变。退休地址不使整次真实反馈失败，也不阻止其他活地址更新。
- 候选生成只枚举present=1的slot。程序仍可读退休slot并依据present自行改变算法；不删除程序、不替换为出生程序。
- `_parameters()`作为旧的“当前活参数顺序”私有工具保留给数值测试；所有VM别名和set地址代码迁到上述新接口。不要使_parameters返回伪造容器来凑退休slot。
- 正在运行的learning_state继续沿用既有未完成计算保护；本轮不擅自取消它。已结束程序的地址稳定由layout解决，不靠新增拒绝图增长的检查。
- `_copy_life`**不能**从trial复制parameter_layout给不同形状的baseline；每个结构维护自己的表。回退结构使用已经吸收实际经历的baseline原表。

### T01.4 必须覆盖的断言

```python
def test_added_node_keeps_existing_numeric_parameter_address():
    c = make_character_core()  # 夹具见T10
    c._ensure_parameter_layout()
    before = list(c.parameter_layout)
    source_slot = before.index(['input_weights', 'read.bit.1', 2])
    d = c.rewrite_candidate(c.propose_rewrite([{'op': 'add_node'}]))
    assert d.parameter_layout[:len(before)] == before
    d._write_parameter_slot(source_slot, .125)
    assert d.input_weights['read.bit.1'][2] == .125
    assert SeedCore.from_state_dict(d.state_dict()).parameter_layout == d.parameter_layout
```

另外参数化检查：删较小编号节点后对应原存活节点的地址仍有效；删除对象后slot退休；删除后新建同端点边不复用slot；新增结果通道不改变旧slot；两边不同形状试用回退时各自表合法；旧快照纯加载再保存的canonical_bytes不变。

### T01.5 所有地址消费者必须同时迁移

下表是当前源码中全部`_parameters()`消费者，不能只修学习写回：

| 当前入口 | 必须改成什么 |
|---|---|
| _prepare_rule，约355行 | 合并_parameter_inputs()，四种规则共享同一slot含义 |
| _learn_values，约645–674行 | 新调用输入来自_parameter_inputs；先收集并验证全部set地址和值，再运行出生梯度，最后按slot写回 |
| _grammar_rewrite的prediction rule，约1458行 | 用descriptor等于`['prediction_bias', key]`的稳定slot，不能enumerate活参数 |
| predictor_and_learning联合提案，约1516行 | 预测读与学习set使用同一个稳定slot；不重新按字典位置配对 |
| next_rewrite的learning目标数，约1599行 | 取T05活跃域内、present=1的slot列表；target是列表中的真实slot编号，不是列表下标 |
| next_rewrite的parameter词表，约1611行 | 生成活slot的parameter.i及parameter.present.i；slot有空洞时不能用range(活参数数) |

新数据进入每条程序之前，输入合并顺序沿原实现：growth输入、调用输入、参数输入；_prepare_rule闭包的extra最后覆盖。不要意外改变现有同名键优先级。

`_learn_values`继续保持当前“先检查整个set输出集合”的规则：任何一项越界、值不能转数或名称非法，丢弃这次整组程序写回；出生梯度是否执行仍由原learn.default决定。退休slot是有效地址，只跳过该项。不要一边解析一边写，避免遇到后面的坏输出时留下前半组改动。

from_state_dict先恢复实际数值容器、节点和边，再恢复layout：缺字段则None；存在时必须是list；元素只能是T01.1列出的路径或null；整数坐标必须是非负int且非bool；非null路径必须解析到一个现存参数，不能重复。非null路径集合必须恰好覆盖_parameter_descriptors()的活参数集合。错误存档按现有ValueError入口处理；不得靠加载时追加、改指或删除slot修补错误存档。clone当前为deepcopy，同样必须复制layout；恢复检查另由from_state_dict负责。

新字段计入_state_view的完整编码成本；不塞入experience_model，不扩大encoding_capacity。当前“只剩1553字节”是memory容器的余额，不能直接当整个Core编码余额。T10一次只读尺寸计算分别报告两个限额、layout字节数和_parameter_inputs编码字节数。沿用当前容量与压缩路径，不另加固定预留比例；若真实尺寸失败，报告具体超出多少，不能删程序或取消输入上限来宣称完成。

## T02 — 一个真实输入构造来源，给候选明确作用域

**修改：** core.py的memory_policy/pair_decider/memory_decider/_learn_values/next_rewrite；experience.py的_run_experience_program、_observe及调用输入构造。

### T02.1 经验输入

- [ ] 把_run_experience_program构造inputs的现有代码完整抽到`experience.program_inputs`，保留phase、mode、mode.<name>、target、target.value、size、alphabet.i及feat.<真实features键>的现有值和类型。
- [ ] _run_experience_program只调用该函数，不留第二份拼前缀逻辑。
- [ ] 在真实观察事务里记录`state['program_feature_names'][mode] = sorted(features)`，每个mode只保留最近一次真实输入的名字；不是无限累积所有值，不保存教师正确动作。该字段纳入现有内存计量和事务回滚。
- [ ] `observed_program_input_names`从该记录取名字；旧存档没有记录时，取已保存submodels里的feature_names，去重排序。仍没有的模式只提供基础phase/mode/target/size和真实alphabet字段，不能凭通道名发明feat字段。
- [ ] 生成器使用这里得到的全名。例如`feat.act.write.bit.2`；删除“feat.+action_channels”的错误拼接。data模式的col/pos/prev等也从真实词表来。
- [ ] snapshot/future_snapshot继续携带program_inputs、程序、程序私有memory和执行额度；program_feature_names只是提案词表，不作为新的数值输入注入程序，不必塞进预测快照。纯快照预测不得修改原model。

具体写入点为`_observe`开头、显式program分支之前，才能覆盖“已接管、不进入_submodel”的实际情况。这里只写字段名，没有目标值。`observe_bounded`的backup在调用前已取得，`observe_data`也有分段checkpoint；两者原有回滚必须覆盖此字段，`predict`不写它。

词表不是不可删除的新内存：在compact_state现有pool中加入每个mode的一条`feature_names`候选，identity固定为`('feature_names', mode, '', '', '')`，排序在现有stream之后，value=0、deviation=1、count=1，仍经同一个_plan_forgetting询问当前memory规则。批准删除时仅删除该mode词表，空字典一并删除，context_dropped加1，新增evicted.feature_names计数；不改概率、计数或程序私有memory。拒绝删除沿用原规则，不绕过。读取器随后从现存submodels.feature_names恢复已知名字；没有则只用真实基础字段。不得为这份辅助词表加一个无法回收的容量障碍。

`program_inputs`只读取已存在的mode；保持原target.value转换：score模式且target>=0时用真实alphabet[target]，否则用target。`observed_program_input_names`按已有mode名称排序，用零值占位features调用同一输入构造器，只取键，不执行程序、不登记新mode；新旧词表中相同键去重后排序。它不声称每个调用都有所有模式的特征，经验程序自己读mode.<name>/phase区分调用。

### T02.2 记忆作用域

每次实际调用提供以下三项，恰有一项为1：`call.policy`、`call.pair`、`call.retention`。保持已有值不变，不给不存在的mem/pair信息伪造数值。

| 作用域 | 可生成输入 | 可生成输出 |
|---|---|---|
| policy | 已有state.updates/bytes/budget/forgetting/context_dropped/views/programs/modes，以及growth/resource/self | w.singles、w.pairs、w.seed、r.views、r.sharp |
| pair | 已有pair.left/right/left.support/right.support/left.weight/right.weight，以及growth/resource/self | pair.keep、pair.weight |
| retention | mem.n及实际mem.i.count/deviation/value，以及growth/resource/self | 对应mem.i.keep |

新短码每次选**一个作用域和一个输出**，不能把一个值自动扇出到所有三套接口。候选代码使用作用域guard，非目标调用不emit，消费者自然使用已有默认值。显式程序若主动输出0，仍按0执行，不能因为0“不好”而忽略。

### T02.3 学习作用域

_learn_values新增真实标识：对每个output_channel提供`target.present.<channel>`，在targets中为1，否则为0。errors、targets等原有实际字段和值保持不变。

新生成读取某个`error.<channel>`或`target.<channel>`的单目标学习候选，先检查相应target.present；没有该目标就不执行本候选的set输出。出生梯度照常；能够跨多个目标学习的一般程序仍可由显式流产生，不强制所有程序仅服务一个目标。

### T02.4 guard编译规则，禁止猜跳转

输入为`code`和标识flag。选代码未使用的最小寄存器g；寄存器使用集合按machine._step中各指令的寄存器参数位置提取，不能把jump目标或整数常量当寄存器。无空寄存器时该guard候选不存在，其他变异及通用字节路径仍可用。

构造：前缀`input g, flag; jz g, N+2`，其中N是原code长度。原code每个jump目标、jz目标统一加2，包括跳到原末尾N的目标；随后拼接原code，不追加覆盖已有输出的emit。末尾N+2按现有VM定义自然停机。

已有程序不在加载时自动包guard；T04把作用域包装作为普通候选，经真实试用决定保留。

寄存器位置表固定：const/input/load的第1操作数是写寄存器；recall为第1写、第2读；context_size为第1写；store/emit的第2为读，且key若为`[r]`，r也算读；erase只有动态key中的寄存器；三元算术/比较/位运算为第1写、第2/3读；tanh为第1写、第2读；jz为第1读；jump/halt没有寄存器。input/load的动态key寄存器同样计入。可用寄存器是0至63；未知或不合法指令不由变异器修解释器，按原候选校验处理。

### T02.5 共享合并函数的明确边界

`_program_call_inputs(role, values)`返回新的dict，不改values：role为policy/pair/retention时增加三项call标识，再合并growth_inputs与values，三项call标识最后写入以准确描述真实入口；其他role只沿用原growth与values合并。参数别名仍在T01指定的调用点加入，不向经验/节点入口凭空加一份几千项参数表。learning的target.present根据当次targets在_learn_values构造；经验的mode/phase由experience.program_inputs构造，不再另建第二份对应逻辑。

对未结束的learning_state和node.machine_state，**继续使用原保存的learning_inputs/machine_inputs及原context**。新增标识只进入下一次新调用；不能把新键merge到旧输入再resume，因为VM绑定包含完整输入摘要。当前正式learning_state已结束，但这条接口约束也要覆盖可恢复运行中的状态。

**确定验收：** 经验候选输入集合与同一次真实调用program_inputs的键集合匹配；policy候选不读取retention专属数据；感觉学习guard在评分调用不产生set输出；在感觉目标存在时仍产生原输出；既有显式零策略继续能把w.seed设为0。

## T03 — 机会轮转与短码枚举，消除参数数量造成的串行等待

**修改：** core.py的next_rewrite/_grammar_rewrite及rule_call_contract。

### T03.1 全局游标不重置

`index=self.search_cursor; self.search_cursor+=1`仍只执行一次。来源字符串新增`local_program_mutation`，同步PROPOSAL_SOURCES及来源序列化校验。不能手动跳到能给正确答案的rank。

分支固定如下：

```text
奇数index：仍按原算法生成任意字节串并解析。
  若得到合法非空operations，返回原byte_enumeration。
  否则返回_local_program_rewrite(index//2)。
偶数index：先尝试已学proposal及对应已有节点的完整rewrite输出。
  若合法，沿用其优先权。
  若无合法输出：
    index%4==0 -> _structured_rewrite(index//4)
    index%4==2 -> _short_program_rewrite(index//4)
```

不删除完整字节路径；不把“未解析出合法候选”变成整次反馈失败。对任意用户自改提案不能承诺出生轮转仍无条件公平，合同明确“实际进入出生分支时”。

以上新分配只用于`contract is None or contract.entry == 'feedback'`。非feedback的严格计算合同保留当前以contract.samples/contract.node生成程序的路径和来源，不套入23族或经验程序变异。`search_cursor`只在next_rewrite入口加1一次；全部helper不得加游标、写growth_state或安装操作。proposal规则输出优先，其次按node_id升序读取已halt的节点完整rewrite输出；解析异常只让这一来源失败，沿既有异常集合处理，不增加重试循环。

helper返回RewriteProposal或None；_structured_rewrite的source='fixed_grammar'，_short_program_rewrite的source='short_code_enumeration'，_local_program_rewrite新增source='local_program_mutation'。新source加入core.PROPOSAL_SOURCES；runtime和证书恢复使用现有共享_validate_source，不另复制来源白名单。旧adaptive_experience来源保留可读，以免历史记录被新实现拒绝；只是新调度不再产生它。

### T03.2 结构族

_structured_rewrite移用当前_grammar_rewrite中的23类及其构造逻辑，去掉偶数turn的adaptive/fixed_priority抢占。

类别使用**固定名字列表**，不能因为某类当前为空就删掉类别改变其余排名：learning、prediction_bias、input_weights、prediction_weights、action_effects、observation_effects、conditional_effects、disconnect、connect、add_node、delete_node、memory、program、learning_program、prediction_rule、selection_rule、proposal_rule、memory_rule、experience_program、experience_capacity、experience_law、predictor_and_learning、world_models_memory。

`family=ordinal%23; rank=ordinal//23`。当前该类没有合法目标时返回None并记录本机会无候选，不循环扫描、不拦截后续机会。connect候选不含已有边；disconnect只含现有边；delete_node在只剩一个节点时为空。

族内使用原build公式，slot=rank%当前族合法条目数。参数路径按字段、通道/源名称排序、节点编号升序；节点按node_id，边按(source,target)排序；connect枚举所有未连接的有序端点对再枚举原weights值序；memory键按名称。空族只产生NO_CANDIDATE，本次不得递归换另一个族。learning值序沿原[0,1,其余从.99到.01]及四字段顺序；weights仍为−24/8至24/8、步长1/8。其余固定程序构造沿当前代码，只有本计划列出的地址/作用域/proposal修改。

这使add_node机会每92个全局游标出现一次，而不是旧184个；它仍是候选，不强制接纳或生长固定数量。experience容量只占自己的类别，不靠混合recent_bits占据多数机会。

### T03.3 配对枚举的精确算法

不得用浮点sqrt反解大整数；使用math.isqrt：

```python
def unpair(n):
    diagonal = (math.isqrt(8*n + 1) - 1) // 2
    b = n - diagonal*(diagonal+1)//2
    return diagonal-b, b

def pair(a, b):
    s = a+b
    return s*(s+1)//2+b
```

短码仍7角色，顺序不变。`role=ordinal%7; local=ordinal//7`；`target_rank, code_rank=unpair(local)`；target取当前合法目标表中的`target_rank % len(targets)`。目标表为当前节点、活参数slot、单个experience程序或对应规则，不是先遍历所有参数才进入下一表达式。

`stream=code_rank%2; length_rank, word_rank=unpair(code_rank//2)`；主体长度`1+length_rank`。保持当前原子集合并加入T04规定的真实上下文指令；word_rank按原子数作小端进制解出固定长度主体。长度超过VM允许的4096减后缀长度时本候选为空；word_rank超出该长度能编码的范围时本候选为空，不取模偷偷重复前缀。

隐式后缀只为本次选定输出生成emit，读取最后写入的寄存器；显式流不附加覆盖输出的emit。proposal角色的隐式字节单输出改按T04完整操作模板生成，不继续生成必然无效的单字节提案。

### T03.4 短码的目标、输出和输入次序

七角色顺序固定为node、learning、experience、prediction、selection、proposal、memory。`target_rank`按下表取目标（空表返回None）。

| 角色 | 目标列表和后缀 |
|---|---|
| node | node_id升序；隐式只emit state |
| learning | 活跃slot升序；再以output_channels顺序枚举目标channel，组成(slot,channel)列表；隐式只emit set.slot，并包target.present.channel guard；该隐式流的error/target输入只列该channel |
| experience | 已有mode名称排序，再按0..size−1列出(mode,p.index)；隐式只emit所选p.index，并包mode.<name> guard；没有mode时无隐式候选，显式通用流仍保留基础phase/mode/target/size输入及p.0输出 |
| prediction | 当前output_channels原顺序；隐式只emit选中channel |
| selection | 当前action_channels原顺序；隐式只emit action.channel；无动作通道则该隐式候选为空 |
| proposal | 一个目标；隐式直接取_structured_rewrite(code_rank//2)的operations编译，不能嵌套调用next_rewrite；显式输出rewrite.0至rewrite.255 |
| memory | scope顺序policy、pair、retention；每个scope按T02表中输出顺序列出(scope,output)；retention维持当前可枚举mem.0至mem.15；隐式与该scope的显式加速流都包scope guard |

learning显式流不自动包target guard，保留跨目标和learn.default改写能力；它的输入包含全部当前output_channels的error/target/prediction/target.present。完全一般的memory程序仍通过局部变异和任意字节路径可达，scope guard不成为安装限制。

输入词表顺序固定为：当前该角色原输入顺序，接真实新标识，再接growth键排序；去重保留首次出现。experience例外，使用T02唯一构造器返回键的字典序；learning的slot用稳定编号升序。memory按所选scope的T02输入顺序，retention的i从0到15。不得把set/dict迭代次序当搜索规范。

原子顺序固定：input（输入词表外层、r=0/1内层）、load r,'0'、store '0',r、const（−1/0/1外层、r内层）、add/sub/mul（op/dest/left/right逐层0/1）、新增context_size r、recall dest,address（逐层0/1）、显式emit（输出键外层、r内层）。word_rank的小端解码沿T03.3。隐式后缀的最后写寄存器只取主体中静态最后一个写指令的目的寄存器，主体没有写则取0；不把它当控制流上必定有值的证明。最终code包含guard、emit和halt后的总长度不得超过4096，编码与安装仍走原校验。

用于验收反求游标的公式：`code_rank=2*pair(body_length-1,word_rank)+stream`，`local=pair(target_rank,code_rank)`，`ordinal=7*local+role`，`index=4*ordinal+2`。测试仅在无有效学得proposal/节点rewrite的夹具中使用此式；正式主体有效自提案优先是已定行为。

验收用pair函数反求选定两指令程序的游标，直接生成一次核对；不得为找该程序循环数百万次。旧 tests/test_core_learning_paths.py 中精确旧公式断言改为新公式，其他恢复/输出/来源断言保留。

## T04 — 让已有程序可以逐步变，而不是不断从头枚举

**修改：** core.py新增_local_program_rewrite；经验/记忆/学习输入使用T02定义。

### T04.1 角色与变异分配

角色仍为node、learning、experience、prediction、selection、proposal、memory。`role=ordinal%7; local=ordinal//7; kind=local%7; variant=local//7`。node目标用`unpair(variant)`得到节点排名和该节点变异排名，其余角色直接用variant。

7类变异固定为：

| kind | 操作 | 目标顺序和取值 |
|---|---|---|
| 0 | 替换一条literal input的键 | input指令按位置排序；候选键由T02实际词表排序；用unpair选择位置/键 |
| 1 | 替换一条emit的源寄存器 | emit按位置排序；选择该位置之前被写入的寄存器，升序；无可用寄存器则无候选 |
| 2 | 改一条const的数值 | const按位置；值序0、1、−1、1/2、−1/2、2、−2；两个维度用unpair |
| 3 | 给当前程序增加作用域guard | memory按policy/pair/retention各一个；learning按output_channels的目标标识；其他角色无该变异 |
| 4 | 在末尾halt前插入一段有限计算 | 使用新短码解码器的主体；保留原完整程序，按插入点同步变换jump/jz目标 |
| 5 | 删除一条指令 | 按原程序位置选；跳到被删指令的目标映射到删除位置的下一条；其后目标减1；删除halt也是候选，VM原有自然停机规则继续 |
| 6 | 该角色既有出生复位候选 | node→DEFAULT_PROGRAM；learning→空程序；experience→code=None且保留program_memory；四类rule→code=[] |

这些变异都是Core生成的RewriteProposal，经同一develop与试用接纳。不得在restore或教师入口直接执行。变异种类没有“根据正确字节改输出”的分支，也不检查当前课程是AB还是其他任务。

每个“选择”均有确定公式：kind0、1、2用`a,b=unpair(variant)`，指令位置为合法位置列表[a%长度]，键/寄存器/数值为对应列表[b%长度]；node角色先用unpair取得node_rank和新的variant。kind3按variant%可用flag数；kind5按variant%原指令数；kind6忽略variant。role没有安装程序时，kind0至5返回None，kind6照旧生成出生候选；experience的None与learning/rule空代码区分处理。

kind4只在最后一条为halt时插入到它之前，否则插入原末尾p=N；用T03.3的长度/word_rank配对解码一个**无后缀、无guard、无jump/jz的主体**，原子取该角色的input/load/store/const/算术/context_size/recall。variant为配对输入，长度=1+length_rank。超长或word_rank超出固定长度编码范围时返回None。这样不必猜两段代码的跳转基址。长度m插入位置p后：原jump/jz目标t<p不动，t>=p改为t+m；原先指向halt/末尾的跳转仍指向原halt/末尾，顺序执行到p才进入新段。kind5删除位置p时，目标t<=p不动、t>p改为t−1；原跳到p现在跳到原下一条，删最后一条则到新末尾。两种变异都使用T02寄存器/跳转格式，不把整数常量当地址迁移。

本轮不增加候选排行榜、无穷重试、第二优化器或统计拒绝。完全相同的候选由T05统一处理。存在动态跳转输出的程序仍可被字节/显式流改写；结构变异的跳转映射仅操作VM明确的字面jump/jz目标。

### T04.2 当前程序的三条可核对变异实例

1. `input r1,feat.write.bit.2; emit p.0,r0`可提出input键更换到真实`feat.act.write.bit.2`，也可提出emit源改r1。它们各自只是候选；位值为负时直接作概率质量仍可能无效，不能据此宣称已变成有效经验学习器。出生复位候选能恢复原有经验统计路径，也必须真实试用。
2. 当前memory读取mem.0.deviation的程序可提出retention作用域guard；其他调用不emit，因此使用本来就存在的形成默认值；retention内保留原算法。
3. 当前learning程序可提出target.present.read.bit.0的guard；评分时不再错误执行这一候选的set，感觉目标存在时保留其动作。

### T04.3 完整proposal模板

新proposal隐式候选先从_structured_rewrite取得一个合法operations数据，再用以下编译器编成VM输出，不能输出只有一个字节的伪提案：

```python
def proposal_literal_program(operations):
    raw = canonical_bytes(operations)
    if len(raw) > 256:
        return None
    code = []
    for i, value in enumerate(raw):
        code += [['const', 0, value], ['emit', f'rewrite.{i}', 0]]
    return code + [['halt']]
```

现有proposal fuel不一定够完整输出，必须同步在rule_call_contract()['fuel']增加proposal项，令实际现有`_rule_fuel('proposal')`返回`max(machine_fuel, 2*256+1)`，即模板最多513条；其他角色fuel保持现有值。当前没有_role_fuel接口，不得另造同义函数。这是既有256字节输出接口的精确最坏指令数，不是任意加大证明预算。严格证明量子仍照原入口显式处理，不能吞掉ExecutionFrontier。

新增候选不含任务答案。它使程序能真的提一个通用结构操作，之后仍可被自己的经历和变异改写。

### T04.4 历史读取保持可达

短码原子补入`context_size r`以及`recall r,address_register`，r和address_register取现有0/1。retained_context仍按现有按需完整提供，不裁剪过去、不每次无条件编码历史。recall地址非法仍由原VM处理；不让教师代替核心选“正确记忆”。

## T05 — 活跃参数域、容量和无变化候选统一

**修改：** core.py bind_channels/add_result_channel/_structured_rewrite/rewrite_candidate；experience.py容量常量；runtime.py develop。

### T05.1 结果通道注册

add_result_channel不再临时把结果通道传入bind_channels。结果需要输出行，不需要input_weights行。为使注册、重绑和恢复一致，按下面存储域实现；**不能只删bind_channels调用而保留原同域恢复检查**。

定义：I=set(input_weights)，O=set(prediction_weights)，A为action_effects各行共同存储的动作键集合；P=set(prediction_channels)，R=set(result_channels)。I/O/A是保留的存储域，P/R/action_channels是当前启用域。旧存档允许I里保留evaluation，允许O里保留旧obs.signal。

唯一存储不变量：

```text
P <= I <= O；P与R不交；P|R <= O
set(prediction_bias) == O
set(observation_effects) == set(action_effects) == set(conditional_effects) == O
每行observation_effects的键 == I
每行action_effects/conditional_effects的键 == A；set(action_channels) <= A
input/prediction/conditional向量长度 == node_count
```

采用完整的“存储输入×存储输出”矩阵是为了与旧恢复格式、旧参数身份和重新绑定共用一种规则；出生提案只在下面定义的启用域取样。不能为了消除闲置参数把旧值删掉，也不创建假的新输入。

`_ensure_output_channel(channel)`不触碰prediction_channels/result_channels或历史last字段。缺输出行时创建：prediction_weights[i]=`(_u01(seed,'readout',channel,i)-.5)*.2`、bias=0、三个effects空dict；已有输出行保留全部原值。随后把observation_effects该行缺少的I键补0，把action_effects缺少的A键补0，conditional缺少的A键补长度node_count的零向量。A取当前action_channels与全部已存action_effects键的并集，按名称排序；不能因为新结果只见到当前动作而漏掉旧存储动作。

`bind_channels`顺序固定：

1. 保留原pending/未完成learning检查及_channels校验；拒绝新observations与既有result_channels重名（同名既作延迟评分又作感觉通道会导致output_channels重复）。
2. 如果确实新增存储参数，先T01.ensure保存旧slot。每个新观察只补input_weights，公式仍`(_u01(seed,'input',channel,i)-.5)*.4`；不因input行已存在就跳过缺失output行。
3. 更新当前prediction_channels/action_channels；为所有新观察调用_ensure_output_channel，再为所有已存输出补齐新I/A列。既有值用setdefault保留；输入变大时**既有评分行也要补新感觉列**。
4. T01.ensure把所有新参数追加；保持原last_predictions/last_actions/last_observations清空行为。

`add_result_channel`顺序固定：channel经_channels校验；已在output_channels则按原逻辑直接返回；保留pending及未完成learning检查；先T01.ensure，再_ensure_output_channel(channel)，追加result_channels，最后T01.ensure。为保持旧入口可观察行为，成功新增后仍清空三个last字典。它不调用bind_channels、不写input_weights[channel]。若该名字恰是历史未启用的存储输出，保留旧输出数值而不是重初始化。

`from_state_dict`约1986–2039行必须按上面I/O/P/R/A关系校验：两个向量表各自解析并查长度；删除I==O要求；bias/effects外层按O检查；obs effects内层按I检查；动作内层沿现有共同A检查，conditional逐行对应。保留现有数值、向量、pending字段校验。旧I==O存档天然满足新规则，加载时不删除旧行、不补新行、不改变编码。T01.layout在这些容器恢复后再验证。

旧存档已经存在的`input_weights[evaluation]`、obs.signal等闲置参数不删除、不归零；T01先锁定其地址。它们不再进入出生参数提案的活跃域：input/observation来源只取当前prediction_channels；prediction输出只取当前output_channels；动作只取当前action_channels。一般VM与完整字节提案仍可明确读写保留参数，不添加全局禁令。

活跃slot的判定函数与结构参数族共用：prediction_bias/prediction_weights目标在output_channels；input_weights目标在prediction_channels；observation_effects为output×prediction；action/conditional为output×当前action；nodes/edges所有现存项均活跃。parameter_layout中的保留闲置项不退休，只有真正删除对象才null。T01._parameter_inputs仍能读保留闲置项；仅出生搜索目标过滤。

必须有两条跨模块恢复用例：①无旧evaluation输入的新Core加结果后state_dict→from_state_dict→learn_result成功；②先加结果再bind_channels新增sensor2，新结果行含sensor2，旧bias/weights/slot值不变，再恢复成功。只断言“不在input_weights”不足以验收。

### T05.2 容量唯一范围

在experience.py新增唯一常量：

```python
REWRITE_CAPACITY_LIMITS = {
    'max_views': (1, 8192), 'max_programs': (1, 8192),
    'max_keys': (1, 8192), 'max_stream': (1, 8192),
    'buffer_size': (1, 8192), 'refresh': (1, 8192),
}
```

8192沿用当前experience改写入口已经声明的合法上界；删除后面的256/512/1024/4096二次截断。range之外仍按入口拒绝；range内保存值必须等于请求值，不能接受1024却保存512。实际内存仍由experience_budget_bytes和compact_state控制，不增额度。

新结构族容量值序沿用8,16,32,64,128,256,512,1024,2048,4096并加8192；只去掉与当前值相同的项。max_order、alpha、epsilon按现有各自语义处理，不混进容量常量。

_prioritize_experience_rewrites停止作为调度入口，删除其调用与仅为此服务的函数。旧recent_bits保留为历史诊断，不删除；本轮不另造归一化误差驱动的容量策略。后续核心的proposal能读取真实growth结果继续形成自己的方向。

### T05.3 无实际变化候选

develop在已构造candidate后，利用既有CheckpointStore._diff计算实际变化。排除顶层rewrite_count、search_cursor以及仅初始化parameter_layout带来的表示差异；不得排除真实program/config/memory变化。

比较时点必须在`candidate = staged.rewrite_candidate(proposal)`成功之后、`_growth_migration_bytes`之前；比较基准是已经推进游标的staged。取得两份独立state_dict，去掉两边顶层rewrite_count/search_cursor。layout仅在原来缺字段而candidate恰好等于staged._parameter_descriptors()时，从candidate比较副本去掉；已有layout的任意路径改变/null/新增均计为变化。用CheckpointStore._diff比较这两份副本，不修改staged/candidate。不能无条件删两边layout，否则“删边再建同端点、数值相同但slot已退休”会被误判无变化。

若没有实际变化：

```text
status=NO_CHANGE
accepted=False
certified=False
cost=本次generation费用
不建立growth_trial，不扣migration/comparison费用
保留已推进的search_cursor
record_growth_result(reason='NO_CHANGE')
_event/_commit沿原路径完成
```

不能把“动作相同”当无变化；小参数变化、记忆变化、程序变化即使暂时同分也照常试用。该分支只排除数据操作本身无效的候选。

NO_CHANGE时丢弃candidate，只让staged经过现有record_growth_result/_event/_commit尾部。rewrite_count不加，records保持原对象，growth_trial=None；rewrite_status保存该结果，rewrite_due按原尾部清空。搜索生成费只扣一次。状态归属于develop真实试用流程，不添加到严格search_once的证明通过集合，也不把它标为CERTIFIED。恢复对rewrite_status仍用现有dict结构规则；教师汇总按status新增计数，不改变课程打分或晋级。旧来源/旧状态记录都保留可读。

## T06 — 选择来源和试用证据，描述实际发生的控制

**修改：** core._choose_actions、runtime._finish_effect/_finish_growth_trial、scripts.teach.selection_origin/recover_rows/stats。

### T06.1 按动作通道记录最终控制者

在_choose_actions内部增加临时字典origin：初始化为birth_goal或birth_neutral；出生采样覆盖后为birth_sample；selection显式输出action.key覆盖为selection；显式explore触发采样覆盖为selection_sample；节点输出最后覆盖为node。规则存在但没有输出，不改变origin。

last_selection新增`channel_origins`，保留历史字段；birth_sampled_channels从最终origin=='birth_sample'的通道生成，program_sampled_channels取selection_sample，node_channels取node。policy只有出现selection/selection_sample时才为selection，否则为birth（节点覆盖另由node_channels说明）。

两个现存旁支也必须覆盖：候选笛卡尔积>4096的wide.objective采样标`birth_wide_sample`，后续如果被普通采样/selection/node覆盖照顺序改标签；birth_sampled_channels同时包含birth_wide_sample，另加wide_sampled_channels供诊断区分。tick的forced_actions分支每个通道标`forced`，policy仍forced。不能漏掉这些入口而把它们误记为贪心选择或核心自选。

这同时修正“选择程序覆盖了出生随机动作，但日志仍说是出生随机”的已有字段计算问题。不能只修复当前空selection的标签而漏掉这一方向。

last_selection同时记录`sample_digest=sha256_json(samples)`，使用本次_choose_actions已经取得的原samples，不能再抽一次样本。forced分支不伪造此字段。它仅用于判断两边是否读取了同一采样输入；不进入核心评分。

### T06.2 教师分类

selection_origin只做诊断，不重算动作：

- 新字段存在：有birth_sample、birth_wide_sample或selection_sample→exploring=True；无采样且存在selection/node→exploring=None；全为birth_goal/birth_neutral→False；forced→exploring=None且单独计forced，不并入core_controlled。
- 旧字段：沿原历史解释，增加`origin_known=False`；不伪造channel_origins，不改历史JSONL。新行origin_known=True。
- 真实分数、完整正确数、静默数始终包含全部动作，不从分母删除探索。

### T06.3 活动试用附加数据

_finish_effect已经实际计算baseline.tick；立即保存baseline.last_selection及其原始comparison_actions，再把baseline.last_actions换成实际动作进行学习。不可把comparison动作的教师分数拿来给baseline参数做反事实更新。

每次有评分的试用累计以下诊断：

```json
{
  "compared_actions": 0,
  "different_actions": 0,
  "same_actions": 0,
  "shared_sample_only": 0,
  "origin_unknown": 0
}
```

shared_sample_only仅在双方全部动作通道都被同一出生/显式样本决定、样本动作相同且没有节点/selection最终覆盖时增加。部分通道采样只记same/different，不冒称全部差异被遮蔽。

结束时将这些字段写入原growth结果。retained、neutral、observed_improvement仍由原真实任务分规则决定；不自动延长、不拒绝中性、不删探索题、不对外新增动作。

旧活动试用没有这些字段时保留已收样本的unknown，不为它补造覆盖记录；新增反馈按新字段累计。

计数存储字段固定为`trial['selection_comparison']`。_finish_effect把baseline.last_selection深复制到records[id]['comparison_selection']；已有实际selection仍在records[id]['selection']。只在feedback遍历本次selected身份时累计一次，位于records/evaluations提交同一事务内、_compact_evaluated_records之前；不得在动作完成和评分时各加一次。多命令lesson按每个command计数，所以compared_actions表示已比较命令数，不是feedback次数。旧trial首次读取时先初始化本次计数为0，原samples非零则保存到prior_samples_unknown；源码中samples同时累计感觉与评分更新，不能把它当未知动作命令数。新增缺来源命令才增加origin_unknown。此处按实施时读到的真实计数含义修正，避免伪造历史诊断。

每条新记录：有comparison_actions就compared_actions加1，实际动作字典与其完全相同则same加1，否则different加1；缺任一方完整来源则origin_unknown加1，不算shared_sample_only。shared_sample_only还要求双方最终来源都是birth_sample/selection_sample、动作通道非空、每个通道动作相同且两边sample_digest存在并相等；birth_wide_sample不能仅凭同动作推断为同一采样。动作之前已存在、develop补comparison_actions的记录没有离线选择，标unknown。统计字段是附加解释，不参与_finish_growth_trial的保留判定或收费。

## T07 — 课程口径保留真实成绩，明确探索率由核心修改

**修改：** scripts/teach.py仅诊断与报告；docs教学说明。

- [ ] actual_score完整保留，静默−1，发声correct_bits/4−1。
- [ ] ready的真实滚动窗口与90%/7.7位/5%条件完整保留。它们是用户要的实际表现，不因探索而降低门槛或删除样本。
- [ ] report新增实际探索通道来源统计、当前exploration值、normal_choice/exploration/core_controlled分组的origin_known比例。
- [ ] core_controlled只能表示有实际程序控制，不写“更聪明”；探索率不由教师自动降到0。
- [ ] 新结构轮转继续覆盖exploration∈[0,1]的原合法值序；允许核心自然试用较低或较高值。
- [ ] 本轮不增加训练量、不新建冻结测量，不改成只报告贪心成绩。

验收：沿用test_promotion_counts_all_real_actions；新增空selection程序被分类为birth；显式selection覆盖出生采样后该通道不再列为birth_sample；混合来源按T06定义分类。

## T08 — 保留数值与节点语义，禁止为“好看”乱改算法

这不是跳过D11/D12/D15/D17，而是规定它们不得被实施者当作接口bug乱修。

1. _learn_values的当前delta、feature_norm、hidden链式导数、权重上限和边迹公式保持。当前最后一题读出Δz=.7424999944是有效推导，作为回归依据，不用再跑相同正式训练证明。
2. 不将tanh导数改为1，不人为归零饱和节点，不调低正式state_decay，不删保持previous的程序。
3. add_node仍按当前seed与新编号初始化，不复制旧技能；conditional_effects新维度仍为0。不悄悄引入split_node。T01保证新增容量不改坏旧参数引用；T03/T04提供后续接线、参数、程序的自然机会。
4. 经验预测与数值动作评分仍是当前两个可组合的数据通路。不得把经验分布直接作为第二裁判加权到评分，不写课程复制公式。
5. T04让完整历史读取与局部程序变异真正进入候选空间，具体利用方式仍由同一核心形成。
6. 报告区分：参数更新、排序变化、节点变化、预测损失、任务分。节点/改写数不能写成能力分。

验收只复用既有饱和、复合预测、默认梯度、显式替换的测试；如本轮触及其调用点，只在T10合并运行一次。没有证据支持的损失替换、梯度近似或结构继承不属于本方案。

## T09 — 只复用同一次选择里语义相同的规则计算

**修改：** core._prepare_rule、machine新增in_proof_context。**不修改** machine._step、执行证明指令关系或proof_frontier。

### T09.1 适用对象与读集

本优化只针对_prepare_rule产生的纯规则闭包：没有跨调用machine_state，memory初始为空，context/fuel/capacity在闭包生命周期内固定。缓存只活在这个闭包，退出本次选择后丢弃。

扫描所有input指令：键为字符串则加入literal_read_keys；只要有动态键（例如`input r,[register]`），设置dynamic=True，不使用按读集缓存。跳转不影响安全性，因为读集取所有分支的input并集。recall读取的context在闭包内相同，不需要截断或禁止它。

### T09.2 缓存键与完整输入限制

每次run(extra)：先按原语义核对完整输入编码长度，再决定能否复用输出。

base输入已经固定。base和extra键不重叠时完整JSON长度可精确计算：

```python
size = base_bytes
if extra:
    size += len(canonical_bytes(extra)) - 2 + (1 if base_inputs else 0)
```

其中base_bytes为`len(canonical_bytes(base_inputs))`，规范编码固定无空格。存在键覆盖时使用完整合并编码计算；不可套上面公式。程序字节长度只检查一次。保留原262144字节上限及相同异常，不绕过容量语义。

静态读集缓存键为每个literal_read_key的实际值（extra优先、其次base、缺失按原输入0）；以canonical_bytes编码。程序、context、fuel、capacity已经由闭包固定，不跨闭包共享。

无缓存项时沿原execute执行完整输入，检查Done，再存outputs的独立副本。命中只返回outputs副本；不能返回旧frame.binding作为新调用证明，不复用可变state，不更新经验或参数。

### T09.3 严格证明路径

machine.in_proof_context定义为`return _proof_tape.get() is not None`。为True时关闭该普通运行缓存，走原execute/tape.invoke，保持实际指令见证与资源前沿。这里没有“模拟跳过搜索”；只是未改变的证明执行。

### T09.4 确定验收与一次性能测量

1. 512候选，预测程序只读state.7：预测VM实际执行1次，而不是512次；selection另执行其原调用。最终动作、候选logit和原实现相同。
2. 程序读action.motor：不同该输入值不得误命中。
3. input使用动态键：实际执行次数保持原数。
4. 带recall、同context：输出相同；新闭包或新context不继承旧缓存。
5. 刚好跨输入字节上限的extra仍失败，不因缓存命中越过检查。
6. 证明上下文下仍有原见证数量；篡改输入证明仍拒绝。
7. 工程完成后，仅对保存终点的一个只读动作选择做一次带计数的前后比较；不feedback、不器官执行、不保存主体。真实下一批如另获授权，用已有墙钟记录观察整轮吞吐，不许把一次动作加速比例冒充全流程比例。

## T10 — 现存主体接续、集中验收与交付

### T10.1 旧数据兼容边界

- 旧字段缺失时不在load里自动加字段然后改digest；新metadata只在实际新事务/候选首次需要时形成。
- 已保存的program、学习参数、memory内容不由维护脚本批量改写。现有坏程序通过T04的自然候选替换，真实保留/撤回照原机制。
- 当前7919起的活动trial保持operations、baseline、已得−1/4对−1/4、1/2反馈及费用；不直接改为通过，不重放第一次反馈。新增加的覆盖诊断对旧样本记unknown。
- 本计划不改变当前固定程序的VM指令解释、显式经验接管、记忆显式零输出或出生梯度，所以不通过“换解释”隐性删掉现存程序。
- 新增参数地址表属于后续图/通道变化的表示迁移，baseline独立迁移；历史contexts仍按migration_records迁移状态向量。
- 新layout和词表加入现有序列化/差量存储，不另建第二份checkpoint。restore→继续反馈沿保存的evaluation/command身份；不为补诊断重跑动作、重发反馈或重复扣费。
- rule_call_contract version由当前6递增至7，proposal_generation由5递增至6。写入新调度、参数地址、输入scope和缓存语义。旧严格证书不能跨新合同复用，仍由原context digest机制处理。
- 已完成批次004的request/result不重写。新的正式课程须新建身份并绑定新源码；不得继续向004的64题结果追加行再说原课完成。

### T10.2 新测试文件的共享夹具

```python
import copy
import pytest
from mind_seed import CoreConfig, SeedCore, SeedRuntime, GoalSpec, ToySignalOrgan
from mind_seed.organ import CharacterOrgan
from mind_seed.machine import execute
from mind_seed.schema import canonical_bytes

def make_character_core():
    return SeedCore(
        CoreConfig(initial_nodes=3, initial_edges=2, exploration=0),
        prediction_channels=tuple(f'read.bit.{i}' for i in range(8))+('read.present',),
        action_channels=tuple(f'write.bit.{i}' for i in range(8))+('write.present',),
    )

def make_runtime(tmp_path=None):
    c = SeedCore(CoreConfig(initial_nodes=2, initial_edges=2, exploration=0))
    r = SeedRuntime.local(c, ToySignalOrgan(drift=0, action_gain=0),
                          checkpoint_dir=tmp_path)
    r.set_goal(GoalSpec.feedback(), authority='owner')
    return r
```

夹具用于测试，不指向正式目录。需要试用预算的测试在该夹具已有BirthSpec预算内安排；若不足按测试本身显式创建预算，不改正式资源。

### T10.3 必须落成测试的输入与断言表

| 测试名（均放test_growth_contract_repair.py） | 明确输入与必须断言 |
|---|---|
| test_added_node_keeps_existing_numeric_parameter_address | T01示例；原slot仍写原节点 |
| test_deleted_node_retires_only_its_slots | 删除节点1；其slot为null；原节点2的slot路径变为节点1且值保留 |
| test_reconnected_edge_gets_new_slot | 删0→1再连接；旧slot退休，新slot在表尾 |
| test_result_channel_does_not_create_fake_input | add_result_channel('evaluation')；不新增input_weights['evaluation']；预测结果字段完整 |
| test_result_channel_roundtrip_and_real_feedback | 新Core注册evaluation；恢复；tick→learn→learn_result正常，result bias真实更新 |
| test_new_sensor_extends_existing_result_row | 先注册evaluation再绑定sensor2；所有已存output行包含sensor2；恢复后旧值和旧slot不变 |
| test_legacy_equal_domains_still_load | 旧I==O存档完整加载再保存编码不变，不清理evaluation输入行 |
| test_layout_rejects_duplicate_or_missing_live_paths | 重复路径、漏活路径、指向缺失边各拒绝；合法null+全活集合通过 |
| test_legacy_parameter_load_preserves_encoding | 缺layout状态读回；canonical_bytes完全相同；图修改后才有layout |
| test_retired_write_cannot_change_new_node | 向退休slot写.75；所有活参数不变；返回False |
| test_experience_input_names_match_actual_features | channel_features({'sensor':1},{'motor':−1})；候选含feat.obs.sensor/feat.act.motor，不含feat.sensor/feat.motor |
| test_memory_scope_guard_preserves_explicit_zero | policy调用中显式const0仍生效；retention专用guard在policy不emit |
| test_learning_target_guard_does_not_overwrite_feedback | 只给evaluation目标；感觉guard不set；出生评分参数仍改变 |
| test_guard_rebases_jump_and_end_targets | 输入包含jump/jz和跳到末尾；包装后匹配scope行为与原程序相同，非匹配无输出 |
| test_pairing_reaches_two_instruction_program_without_parameter_sweep | 用pair反算一个地址、两指令程序；改变参数数不要求先遍历全部地址 |
| test_structured_families_do_not_lose_node_slot | 连续23个结构ordinal的族名齐全；空disconnect不挪动add_node族 |
| test_invalid_byte_fallback_mutates_a_current_program | 选已知非法短字节游标；source=local_program_mutation；只推进一次游标 |
| test_local_emit_mutation_reads_written_register | input r1后emit r0；存在emit r1候选；原Core程序未被改写 |
| test_local_scope_candidate_does_not_install_itself | 生成guard候选后正式对象字节不变（除搜索游标）；只有rewrite_candidate改变副本 |
| test_proposal_literal_emits_complete_operation | 编译[{'op':'add_node'}]；执行后按字节拼接JSON完全相等；fuel足够，不安装到正式主体 |
| test_capacity_1024_is_not_silently_512 | buffer_size请求1024；candidate保存1024；原主体仍512 |
| test_capacity_outside_declared_range_is_rejected | 0与8193分别非法；原字段不变 |
| test_no_change_candidate_does_not_open_trial | 设置与现值相同的参数；NO_CHANGE、无trial、仅generation收费、游标推进一次 |
| test_small_real_change_still_gets_trial | 参数改变一个可表示非零差量；不能以同动作/同分判NO_CHANGE |
| test_empty_selection_is_birth_control | selection仅input+halt；最终origin仍birth，不标程序控制 |
| test_selection_override_removes_birth_sample_origin | 固定采样夹具并显式selection输出；覆盖通道origin=selection，不留birth_sample |
| test_trial_shared_samples_are_diagnostic_only | 双方全通道同样本、同分；shared_sample_only增1；neutral仍可保留，不增加反馈要求 |
| test_old_trial_does_not_invent_past_origins | 旧trial无新字段；旧样本记unknown，不凭当前规则反推 |
| test_rule_cache_only_reuses_equal_static_reads | state-only预测512候选仅1次execute；action-reading按实际值分开 |
| test_dynamic_input_disables_rule_cache | 动态input键程序；调用次数不减少，结果不变 |
| test_rule_cache_keeps_input_encoding_limit | 已缓存后给超限extra；仍得到原输入容量错误 |
| test_proof_execution_keeps_witnesses | 证明上下文不使用普通缓存；check_future原路径能检查且篡改拒绝 |
| test_trial_restore_keeps_layout_and_one_feedback | 新增节点trial、中间恢复、第二次反馈；实际评分无重复，baseline和candidate表分别正确 |
| test_running_learning_keeps_original_input_binding | 未halt帧+原learning_inputs；新代码恢复并继续，仍用原输入摘要，不merge新标识 |
| test_feature_names_observation_rolls_back_with_state | 成功观察记录真实键；故意不足的夹具预算使观察失败时，全state回到backup，predict不写词表 |
| test_feature_names_compaction_uses_existing_policy | 授权删除词表时回收并计数；memory规则拒绝时不另行删除；程序私有memory不受影响 |
| test_same_values_reconnected_edge_is_not_no_change | 同操作中删除边再按相同值连接；旧slot退休、新slot追加，develop不能判NO_CHANGE |
| test_wide_and_forced_origins_are_not_goal_choices | >4096候选走birth_wide_sample；forced_actions走forced；不记为正常贪心或core_controlled |

表中凡需要结构操作或读写，均通过项目真实API。禁止只断言新函数调用了几次而不检查它对地址、输出、评分或恢复的意义。

以下代码补齐最容易只修入口、漏掉恢复的三项实际用例，加入上述同一测试文件；其中新增字段/方法由T01/T05实现，当前不能声称这些用例已通过：

```python
def test_result_channel_roundtrip_and_real_feedback():
    c = make_character_core()
    c.add_result_channel('evaluation')
    assert 'evaluation' not in c.input_weights
    d = SeedCore.from_state_dict(c.state_dict())
    obs = {name: -1.0 for name in d.prediction_channels}
    act = {name: -1.0 for name in d.action_channels}
    d.tick(obs, forced_actions=act)
    context = d.capture_context()
    d.learn(obs)
    before = d.prediction_bias['evaluation']
    d.learn_result(context, {'evaluation': 1.0})
    assert d.prediction_bias['evaluation'] > before
    assert canonical_bytes(SeedCore.from_state_dict(d.state_dict()).state_dict()) == canonical_bytes(d.state_dict())


def test_new_sensor_extends_existing_result_row():
    c = make_character_core()
    c.add_result_channel('evaluation')
    c._ensure_parameter_layout()
    old_layout = copy.deepcopy(c.parameter_layout)
    old_bias = c.prediction_bias['evaluation']
    old_weights = list(c.prediction_weights['evaluation'])
    c.bind_channels((*c.prediction_channels, 'sensor2'), c.action_channels)
    assert c.parameter_layout[:len(old_layout)] == old_layout
    assert c.prediction_bias['evaluation'] == old_bias
    assert c.prediction_weights['evaluation'] == old_weights
    assert all(row['sensor2'] == 0.0 for row in c.observation_effects.values())
    d = SeedCore.from_state_dict(c.state_dict())
    assert canonical_bytes(d.state_dict()) == canonical_bytes(c.state_dict())


def test_capacity_1024_is_not_silently_512():
    c = make_character_core()
    c.ensure_experience()['buffer_size'] = 512  # 仅测试夹具
    proposal = c.propose_rewrite([
        {'op': 'experience', 'field': 'buffer_size', 'value': 1024}
    ])
    d = c.rewrite_candidate(proposal)
    assert d.memory['experience_model']['buffer_size'] == 1024
    assert c.memory['experience_model']['buffer_size'] == 512
```

其他表项按给出的真实输入和明确断言实现。需要统计execute次数时只包装测试进程内core.execute、调用原execute并计数；不替换其返回值。需要指定提案时可在夹具的next_rewrite入口返回事先构造的合法提案，但原develop/migration/feedback/restore必须真实运行；不能mock它们然后宣称贯通。

### T10.4 一次集中命令

完成T01至T09并读diff后，在项目根目录运行一次：

```powershell
python -X utf8 -m pytest tests/test_growth_contract_repair.py tests/test_growth_parameters.py tests/test_growth_generation.py tests/test_growth_experience_inputs.py tests/test_core_learning_paths.py tests/test_learning_growth_repair.py tests/test_open_growth_runtime.py tests/test_open_experience.py tests/test_experience.py tests/test_teaching.py tests/test_real_learning_feedback.py tests/test_future_learning_paths.py tests/test_future_proof_resources.py tests/test_adaptive_rewrite_proposal.py tests/test_feedback_changes_candidates.py tests/test_rewrite_sustained_improvement.py -q
```

实施时新增回归按参数、生成、经验及跨模块四个职责文件拆分，避免子代理同时编辑同一测试文件。最后三个旧测试直接依赖本方案撤销的adaptive抢占规则，随该合同一同更新并纳入本次集中验收；保留真实反馈、经历可读、恢复及严格证书拒绝检查。

实施中另定位到test_full_growth_loop的两项夹具仍依赖旧adaptive入口，已改为精确反求固定容量族及独立add_node机会，保留真实学习、原Core不变、恢复和生活连续断言。这两项未包含在上方首轮命令，加入失败修正后的窄验收，并在回执单独列出，不伪称首轮已覆盖。

首轮实际结果为340 passed、11 failed。六项属于冻结夹具、旧参数排列地址、直接建边绕过地址表、缺经验模型及旧短码公式；两项将目标真实评分通道误写为裸evaluation；另外三项由共享正动作测试目标将channel_origins字符串误作正动作引起。修正保留原输出/梯度/恢复/证书期望，未为过测改生产规则。后两类及共享目标的三个相邻使用者集中窄验收8 passed；前六项、相邻地址夹具及补充生长循环集中窄验收11 passed。测试命令和原日志均保留在实施回执目录。

该集合覆盖本轮实际触及的参数/候选/经验/试用/教师/严格证明关系；不自动跑全项目。失败时记录具体用例、根因和修复，只重跑受新修复影响的集合。不要把原expected值改成当前输出就算修好。

### T10.5 交付回执的必填字段

IMPLEMENTATION.json最终包含：base_head、final_head（未提交时写null）、changed_files、每个T任务状态、测试命令/退出码/统计、单次选择VM计数及计时、正式主体前后step/digest/余额是否相同、活动trial是否仍1/2、未解决能力现象、未启动训练说明。

新增结果文档 `work/growth_contract_repair/20261109/RESULT.md` 使用以下固定结论结构：

```text
工程已实现：逐条列T01至T09的实际结果。
验收：命令、实际数量、失败/修复范围。
正式主体：是否变化；没有运行则明确仍7920步。
现有自改程序：仍是什么；自然试用替换尚未发生则明确写出。
能力：沿用0/64历史结果，不能改写成修复后成绩。
后续：只有另获训练指令才建立新课程；grant仍为0，数量和停止边界另立合同。
```

### T10.6 文档与提交

- [x] SEED_CORE_SPEC更新参数地址、作用域、调度公式、proposal fuel、无变化候选、来源诊断和缓存；§17关于baseline“不得另外选动作”的旧句改为当前事实：允许同输入离线计算comparison_actions，不执行器官，学习仅用真实动作/结果。
- [x] THEORY_ALIGNMENT_PLAN开头“任务同分再比预测损失”是旧状态，改为现行任务分优先、同分中性；旧历史章节保留日期范围。
- [x] 三份混合WIP保持他人修改。更新它们时只追加本次可证实状态；不删除旧来源，不将本计划当已完成。
- [x] 使用显式路径暂存本次文件；git diff --cached核对后再提交。禁止git add .、禁止顺带提交他人WIP。
- [x] 不以该提交触发新课程，不复用批次004的runner追加第65题。

## 3. 五项总纲检查的已定答案

| 检查 | 本方案的具体满足方式 |
|---|---|
| 同一核心还是新增智能模块 | 所有候选、状态、程序仍属于同一个SeedCore；没有外部学习器 |
| 是否绕过统一器官 | 没有新增器官或世界行为；教师/器官接口不变 |
| 结构是否能自己改 | 保留一般字节路径、显式程序、局部变异、结构提案；不固定最终算法 |
| 是否偷偷固定大脑 | 不强制节点数、探索率、学习程序；现存程序通过自然试用改变 |
| 删除辅助设施后理论是否仍是同一核心成长 | 参数表是地址身份；调用词表是I/O；缓存是纯计算复用；诊断不替核心决策 |

## 4. 实施者不得作出的替代处理

- 不把经验program置None后直接保存正式checkpoint，再说“自然恢复”。它只能是Core生成的候选。
- 不把memory规则所有零输出当错误忽略；显式零可能是核心选择。
- 不强制把当前learning_program改成出生梯度程序；保留自然替代机制。
- 不把readonly副本的表现当正式主体已经学会。
- 不让参数地址漂移问题靠拒绝所有节点生长解决。
- 不把探索题从真实成绩中删除，或把ready改低以获得晋级。
- 不把tanh导数改成1、把正确字节写进核心，或直接添加任务专用预测器。
- 不用删除恢复/预算/外部结果一致性来加速；优化点是重复工作。
- 不伪造新旧源码下的同一份证书；合同变化通过现有摘要机制体现。
- 不承诺“修完必然N题学会”；工程通过与正式学习结果按第0.3节分别报告。

## 5. 施工顺序与完成判定

```mermaid
flowchart TD
    T00[记录当前边界] --> T01[稳定参数身份]
    T01 --> T02[真实调用输入与作用域]
    T02 --> T03[有限搜索轮转与配对枚举]
    T03 --> T04[局部变异与完整提案]
    T01 --> T05[容量与活跃参数域]
    T04 --> T06[真实控制来源与试用诊断]
    T05 --> T06
    T06 --> T07[课程报告]
    T07 --> T08[核对未改学习语义]
    T08 --> T09[同次选择纯计算复用]
    T09 --> T10[集中验收与交付]
```

**可宣布工程完成的条件：** 所有已定接口与上述断言落地；相关一次集中检查通过；旧数据恢复没有暗改主体；已有程序的真实状态如实列出；没有额外机制阻塞生长；三份混合WIP处理清楚。

**不能宣布的事：** 旧坏程序已经自然替换、字节任务已学会、能力必然增强、全项目再无缺陷。这些没有本轮正式运行事实，不能由施工说明代替。
