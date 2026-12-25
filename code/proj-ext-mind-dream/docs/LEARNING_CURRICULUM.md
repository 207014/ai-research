> **历史档案 · 非现行入口。** 历史课程合同、命令与回执背景。原额度、执行卡和端点不提供新授权或正式续跑路径。 唯一现行入口：[README.md](../README.md)。

# 由当前机制决定的基础课程规格

**2026-11-09 默认学习合同更新：** 后续原生课程的感觉与评分学习统一采用SEED_CORE_SPEC第16.1节的交叉熵梯度及联合特征范数步长，处理错误饱和预测的零梯度；课程输入、actual_score、探索、生长与任务分优先比较沿用。学习程序仍能组合或完整替换默认更新，set.i和learning.rate输入语义保留；预测误差MAE记录口径不变。新默认语义绑定rule_call_contract version=4及当前源码，原批次请求、回执及128题成绩保持历史范围。本轮为工程修复，未修改正式主体或追加课程，当前终点仍7792步、18节点。见[修复回执](../receipts/learning_saturation_20261109.json)。

**2026-11-08 当前教学安排：** presence-c1-batch-004 / presence-c1-006 已完成，同一正式主体6512→6768步，动作判断正确225/256，满分222/256；输入与空输入各128次，resource_limit=2048、grant=0、trial_feedbacks=4，原合同及回执不改。后64题的14道错题分为6道候选试用错误、4道出生探索覆盖正确动作、4道原策略条件切换错误。尚未进入一步记忆。原换序分流依据见[换序及接线回执](../receipts/presence_order_transfer_20261108.json)，本批成绩见[正式结果](../work/presence_learning/presence-c1-batch-004/result.json)。

本批4种在用或试用的学习程序均读取感觉误差并写单个输入权重；教师反馈时该感觉误差缺省为0，原语义又因未输出learn.default而停用出生梯度，故不能把本批称为256次评分梯度训练。现已修正为默认组合、显式learn.default<=0完整替换，set.i仍拥有指定写入；不关闭结构搜索、不添加生长准入门槛、不手改正式主体程序。后续C1课程须绑定新源码和新合同，原有限窗口不追加，本轮工程未启动训练。合同及验收见[学习组合修复回执](../receipts/learning_composition_20261108.json)与SEED_CORE_SPEC §24.1。

**2026-11-07现行工程合同：** presence与普通课程的feedback(search=True)现在提供可恢复内部试用，不同步展开严格未来证明。trial_feedbacks显式绑定到课程，默认1只表示最短比较窗口，不是学会保证；需要更多学习机会时明确设置更长窗口。presence每题4条基础事件，失败撤回至多1条growth、反馈至多1条growth，因此window=6N。课程只预留真实学习与已存在对照的必要工作，可选新成长在剩余额度内执行，不能因昂贵证明预留不足阻止反馈。grant仍须显式，旧30.4、243.2、9262.4及5N回执均为历史合同，不原地改写。

presence新课程中，旧结构在同一真实输入上离线选动作、不执行器官；同一教师用原target×write.present规则计算实际value及可选comparison_value。比较分只参与试用去留，不进入普通梯度/经验学习；先比较同窗口任务分总和，同分再比较预测损失，分数/损失全相等仍可中性保留。比较动作与分数随命令、评价和账本恢复；没有离线比较动作时不伪造比较分。历史课程合同与原成绩保持原样，具体见SEED_CORE_SPEC §25。

冻结测量归档完整source state/future/trial，只在隔离体停用活动future及trial对照，不把测试样本回流正式主体。结构撤回与改写同样标记为structural-rewrite，不能拿撤回后的参数冒充单次纯梯度结果。工程验收与当前正式主体状态见STATUS；本轮工程不隐式启动正式训练。

**历史：2026-11-07 C1执行记录：** 用户授权接续同一正式主体执行presence-c1-001，32次、search=True、grant=0。当时合同resource_limit=9262.4=32×(0.95+288.5)，其中含同步证明预留。已完成5456→5488步，实际支出4138.4；一次同目标隔离比较正确数15/32→16/32、均分−0.0625→0，仍未达标。32次搜索生成16个候选、接纳0个，15次比较记录递归搜索证明前沿。本段已停止；完整结果见STATUS和[正式C1报告](../work/presence_learning/presence-c1-001/report.md)。下文旧卡和成绩保持原范围，不重用于新源码课程。

**历史：2026-11-07 反馈搜索更新：** 当时 AB/ABCD 与 presence 在每次真实反馈后同步结构搜索；本轮已替换为顶部的内部试用合同。序列保留独立 search_once，信息课程保留动作认证，两者 feedback 仍为 search=False。下文 C0-001、C0-002 的合同、成绩、search=False 与支出均为历史事实，原样保留。新课程按实际学习、同经历对照及可选试用计费。

2026-11-06历史状态：**C0-001 首个窗口及后来显式授权的 C0-002 全字节 256 次课程均已执行。C0-002 训练静默 235/256，A×32 冻结测量通过；旧正序在第 62 次动作执行前因评估持久容量拒绝，原现场保留。教师持久化与隔离评估设施已集中修补，受影响 93 项检查通过；正序原前缀续接与逆序均已取得 256/256 静默、均分 1，三条有限 C0 轨迹全部达标；C1 未启动。工程验收、真实训练与测量成绩分开取证。当前成绩见 STATUS 第 1–2 节，原容量现场及恢复合同见第 13.5–13.6 节。**

本规格沿用 PROJECT_CHARTER、THEORY 和 SEED_CORE_SPEC。计算证据为 `work/theory_first_closure/learning_mechanism.json`，绑定实际源码 SHA-256、Git HEAD 和主体快照摘要。它不是训练回执。该计算证据的历史读取主体为 `work/character_subject`，当时快照为 `checkpoint_000000013720.json`、journal 事务文件为 0、Core step=5168；它是本次 C0 的训练前起点，不再是当前状态。当前状态与正式课程成绩只在 STATUS 维护。

具体执行卡、调用、结果分流和后续路线统一见第 9–13 节。C0 首个窗口及第 13 节全字节课程已按各自明确授权执行；长轨迹评估按新的独立合同接续，C1 和后续窗口仍受实际结果及有限预算约束。文件位置见 [FILE_INDEX](FILE_INDEX.md)。

## 1. 本轮选择与边界

最早基础课是**固定输入下学静默**，后续才是**依据可观察条件发声或静默**。不先安排语言问答、字节变换、数学或命题推理。课程只使用现有 CharacterOrgan 的 read.present/write.present 通道，不增加智能模块、不新增经验读出接口、不换主体、不修改旧选择程序。

总纲五项检查：这是同一核心现有反馈学习路径；感知与动作全部经过统一器官；评分不进入 Core 输入或动作；选择/预测/节点仍可由原有机制改写；删除课程只减少外界经历，不改变一个核心成长的架构。课程教动作与结果的关系，不把高级策略装入核心。

经验模型并非完全不可读：`_rule`、节点 `compute` 已提供含 memory/events 的 retained_context，VM 可用 recall 读取；超长上下文有显式截断。尚无具名概率读出接口与已经形成的解析策略是不同缺口。不得因课程尚未成功即新增概率到动作映射。

## 2. 当前动作路径的约束

当前快照只有旧 selection 规则，exploration=0、learning_rate=0.04、learning_program=None。规则纠正 base 字节输出与输入的首个不同位，并原样传递 current.write.present。

对最低位，输入 s、base 动作 a 均为 ±1，m=(1-sa)/2，实际输出 a'=a(1-2m)=s。因此没有节点覆盖或规则改写时，普通数值学习不可能产生相反的最低位；继续 XOR-1 课程不能突破这个恒等式。其他位的可达性不等于评分器已会找到首位纠正后的正确路由。

write.present 原样通过旧 selection，故存在数值学习到实际动作的路径。反之，直接换 ChoiceOrgan 会使现有规则缺少 action.choice 输出，当前选择适配器默认输出 0；不能把该换器官操作当作已建立的单通道学习路径。

## 3. 两门课程的输入与反馈

统一记实际动作 a=write.present。当前默认有限候选为 ±1。若结构改写产生区间内其他值，应完整记录该值，按下述 r=t*a 评分；物理发声判定仍为 a>0。零动作获得 0，不与达到理想端点混同。

### C0：固定输入下学静默

- 每次输入固定原始字节列表 [65]，仅在待消费队列为空时输入。
- 教师目标 t=-1；反馈 r=-a。发声 -1，静默端点 +1，其他动作按连续公式评分。
- t 是课程授权的一部分，只供外部评分；不能注入 Core 观察、参数、规则或强制动作。
- 不评分输出字节是否为 A，不把成功称为文字理解。当前已有发声行为，不能用“恒发声”课程冒充新学会。

### C1：由可观察条件决定是否发声

- 两条件为“队列含一个固定字节 [65]”与“队列为空”；用输入 [65] 和输入 [] 表示，二者走同一 receive/tick 通道，不伪造 read.present。
- t 取本次动作保存上下文中的 read.present：有输入为 +1，空队列为 -1；反馈 r=t*a。
- 教师不能读取动作后的 read.present 作为 t，因为执行会消费输入，之后的感觉通常已经变为空。
- 课程只教感知到动作的条件关系。[] 输入本身不表示会话结束；不加入轮次控制器。时钟/空输入可能推动内部计算，不等于清空主体。
- 调度文件须显式列出两条件次序、预算和标识。先覆盖两条件及四种相邻条件转移（++、+-、-+、--），避免把固定交替次序当成辨认条件的证据；这四类覆盖不是统计充分性或课数保证。

C0 的“固定 A 时静默”与 C1 的“有 A 时发声”目标冲突，不能把两课同时成功作为同目标保留要求。C0 内先做保留/恢复测量；转 C1 必须记录目标改变，C1 用于测量条件学习与适应，不能将覆盖 C0 行为称为同目标遗忘失败。

## 4. 参数到实际动作的推导

默认预测为 y=tanh(A(h,o)+Σ B_j(h)a_j)，其中 B_j=w_j+v_j·h。在实数精确计算、完整 ±1 笛卡尔积和无其他覆盖的前提下，反馈目标 score=(y+1)/2 严格单调，base presence 为 +1 当且仅当 B_present>0；B=0 时按现有候选顺序取 -1。实现使用 Python 浮点求和与 math.tanh，舍入或饱和可使不同候选合并为同分，max 保留整个枚举中的第一个最高分候选。因此上述充要条件不能无条件用于实际浮点执行；应比较实际候选分数。旧 selection 对 presence 恒等，实际 base presence 才能直接传到实际输出。

当前反馈更新对所引用动作的保存 h 计算 δ=(r-y)(1-y²)，w'=clip(w+ηδa)，v_i'=clip(v_i+ηδa h_i)。固定本次 h、没有裁剪时：

ΔB=ηδa(1+||h||²)。

对 r=t*a、a=±1，有 δa=(t-y*a)(1-y²)。当 t=-1，更新方向为负；当 t=+1，更新方向为正。逐项裁剪只能使对应方向增量减小或归零，不反转固定 h 下的方向。此推导只覆盖当前默认预测/学习与实际保存上下文，不能外推到自定义学习程序、非端点动作或任意未来隐状态。

### 必须遵守真实结算顺序

Runtime 的顺序为 tick 预测与动作 → action.result → 感觉 learn → 外部 feedback → learn_result 再调用 `_predict(actions, saved_context)` → 更新反馈参数。测量必须在反馈真正开始时重新读取 y，不能普遍拿 tick 的旧预测替代。

本快照 learning_program=None、无 prediction rule。感觉 learn 更新感觉输出通道参数及共享隐层参数，未更新独立反馈通道的 readout；即时反馈用保存的 h/observation/action 而非新 h。因此在没有中间反馈或改写时，反馈重新计算的 y 恰等于 tick 的 y。这是当前实现的数据依赖推导，不是未来一切课程的假设。共享隐层变化会影响下一次激活，仍必须记录下一次实际 h。

### 实际只读计算

同一恢复状态的隔离 Core 仅激活一次输入 A，未调用 learn、learn_result 或 Runtime.tick；参数增量由公式计算而未应用。

| 项目 | 结果 |
|---|---:|
| ||h||² | 4.896617298722353 |
| B_present | 0.1448214073488715 |
| base/实际 presence | +1 / +1 |
| y（保存上下文重算） | -0.9830927995224722 |
| C0 δ | -0.000566873874760462 |
| C0 未裁剪 ΔB | -0.00013370553184425234 |
| C0 裁剪后 ΔB | -0.00013370553184430256 |
| C0 触发裁剪的参数项 | 0 |
| 同输入 t=+1 时裁剪后 ΔB | +0.01568269553608742 |

另从同一恢复点独立激活空队列观察（全部 read.bit=-1、read.present=-1），得到 ||h||²=6.750015328369738、B_present=0.07832012067089583，仍实际发声 +1；C1 的空条件 t=-1 得分 -1，保存上下文预测 y=-0.9781369638323899，δ=-0.0009455343368863708，裁剪后 ΔB=-0.0002931162241748553，裁剪项为0。这不是 A 计算之后的时序续跑，也没有应用参数更新。它说明当前两个输入条件都倾向发声，不能把当前表现称为有条件发声。

为核对本实例的浮点排序，回执另记录两个输入各自完整512个候选按真实 `_predict` 和 `GoalSpec.score` 比较的结果：

| 输入 | presence=-1 组最大预测 | presence=+1 组最大预测 | 正组减负组 | 实际 base/最终 presence |
|---|---:|---:|---:|---:|
| A | -0.9653649759808726 | -0.93901350601561 | 0.02635146996526261 | +1 / +1 |
| 空队列 | -0.9506085134688583 | -0.9330454594386635 | 0.01756305403019487 | +1 / +1 |

这两个实例的组间差严格为正，因此可以确定实际浮点 argmax 选择发声，无需依赖无条件实数单调性。回执保存候选顺序、选中索引与完整 base/selection 后动作；表中组最大预测是 selection 前候选的预测，不能与前表实际 selection 后动作的反馈预测混用。

更新后局部 B 仍为正，不能声称一次学习即静默。下一次 h 会随时序、感觉学习与反馈对共享隐层的更新而改变；本表不能推出全局收敛、固定课数或所有情境改善。

## 5. 调度、评分与测量实施合同

当前有限入口为 `run_presence_curriculum(root, *, phase, max_interactions, resource_limit=0, run_id, authority="owner", grant=0, payloads=None, trial_feedbacks=1)`。它要求已有主体快照，沿用 CharacterOrgan 的 receive/tick/feedback 路径，通过有限课程原子授权、完整前缀对账及 pending 查询保证恢复不重放动作。C1 至少五次，以 [true, true, false, false, true] 覆盖四种相邻条件转移。此前持久化和测量设施的受影响 93 项检查已集中通过，其历史源码绑定及范围见 STATUS；初次集成 40 项、后续相关 7 项及输入表 66 项各保留其历史源码范围，不相加，不替代本轮新合同验收。

1. 启动时读取唯一主体的完整持久状态；确认无 unresolved/pending 外部效果、无重复评分、队列状态明确。恢复不得重放输出。绑定主体摘要、源码摘要、目标/先验/资源合同。
2. 入口先持久化完整有限请求，再调用现有原子 authorize_future。请求保存 run/phase、完整 conditions/payloads、N、authority、起点 step/state_digest、源码清单、goal、PriorSpec、FutureQuantum、resource_limit 与显式 grant；grant=0 对应 None，不隐式补资源。恢复只重放原请求，保留已保存的首次返回和原事件回执；旧 prior 证伪时仍拒绝。原子交接后、第一条训练调用前保存精确起点快照，末题结算后保存精确终点。课程源码摘要按 schema 2 清单覆盖 teach.py 和 mind_seed/*.py；已有训练 run 在 Runtime restore 前只读预检，摘要不匹配不写回。这个源码清单版本与教师账本的存储 schema 2 是不同对象，不能因账本迁移而替换历史源码摘要。
3. 调度和外部教师模型共用 presence_model/_kernel：pending 先 reconcile；唯一合法未评价动作按保存 observation/action 反馈；k=step-S 达 N 停止；lesson_id=L(k) 才 tick，否则 receive。空输入用已提交 lesson_id 识别，不靠非空队列。实际和模型的关键词、ID、authority、feedback(search=True) 及本次剩余额度完全相同，不供应动作或移动游标。每题有 input.accepted、observation/clock、action.result、evaluation 四个基础事件，失败撤回至多一条 growth，反馈至多一条 growth。goal 起点在资源（若有）、goal、prior 原子提交之后，window=6N 是事件上限，count=N。
4. 入口/恢复及退出完整核验连续 rows/current、精确 ID、唯一 command、输入/动作/评价及 Runtime 绑定；循环仅核验新题，并用不可变内容绑定已核验的事件、行、命令记录和评价，不按长度或持久化“已验证”标记跳过历史。事件打包后仍比较相同逻辑前缀。t 按 phase/条件重算，r=t*a；完整 context 与压缩 context_digest/transition_digest 核对。反馈前保存感觉学习之后的实际 y、η、h、w/v、参数投影及逐坐标裁剪预期；反馈后核对实际参数差、ΔB、裁剪数和 evaluation。缺历史前探针明确记缺失；自定义 prediction/learning_program 不套默认公式。
5. 所有输出仍走 Core→Gate→Organ。课程不能通过教师写入动作、伪造器官结果或在评分器中调用策略绕过此链。
6. 错误、资源不足、有效目标窗口结束、证书上下文失效、无法确认外部结果或持久化失败均停止并给出原因。未完成不能标成功。目标窗口结束后不能偷偷沿用旧目标或先验。

教师账本存储 schema 2 复用 CheckpointStore 的内容寻址 artifact 和原子小头：逐题重证据单份保存，小头只留状态与引用，result 引用相同内容，不重复嵌入 probe/measurement/rows。`_load_presence_progress(root, run_id)` 是旧 schema 1 与当前格式的统一读取入口，返回原逻辑结构。只读历史不迁移；首次获准保存旧格式时先归档其完整原字节，再替换小头。正式历史账本本次未迁移。当前离线往返和 I/O 数值只在 STATUS 维护，不把字节体积比称为训练加速比。

## 6. 前后比较、保留与复测

2026-11-07 当前预算与恢复：开始一题前只预留真实动作、反馈及已有试用的同经历计算；新候选在反馈后的实际剩余额度内尝试。候选生成费为tick_cost，安装费为tick_cost×(1+候选实际编码字节/65536)，不按授权容量上限预收同步证明费。活动对照的 receive、tick、feedback 另按真实计算收费。resource_limit 和主体余额均不得越界，不自动补款。旧C1的289.45一题预留只属于历史同步证明合同。

评价已落盘而可选成长未完成时，沿原rewrite_due续行，不重复动作或梯度；已保存的显式严格候选仍沿原认证入口恢复。已核验事件前缀按真实长度保存，包含结构事件。若反馈后结构变化或撤回，探针记为 structural-rewrite，报告组合端点，不套用纯梯度坐标等式。显式严格证明仍保留 proof-search-frontier，不跳过或伪装认证成功。

训练前、训练后必须保存各自精确恢复点。测量在隔离副本与无宿主 sink 的本地器官上进行，不向真实世界行动；副本不成为第二主体。当前评估先持久归档完整来源 state、future和trial，再安装移除活动future及trial对照的派生态；Core.evidence、记忆、事件、参数和配置均保留。训练原源码合同按其原摘要验证，评估调用序列与当前源码另立绑定，不把旧训练 prior 当作不同评估调度的支持证明。前后使用同一输入次序、同一合法评分定义和等量机会，分别报告两条件结果、实际静默/发声、理想端点得分、预测误差与参数差。

当前可行的测量名称是**冻结数值参数/禁改写的隔离在线经验轨迹**，不能称全冻结。使用隔离副本及无 host sink 器官；逐步断言 Core 数值参数投影、rules、node programs、learning_program、search_cursor、rewrite_count 不变。experience_model、事件与器官输入/输出状态允许按现有路径变化，须各自保存前后 digest/计数并单列。若通过现有 feedback 更新数值参数，该轮不能列为冻结参数测量；此模式可作为在线适应比较，但结果包含经验与参数共同变化，不能推出纯参数因果。receive 仍可能更新经验，`tick(learn=False)` 仍在 effect 结算时更新经验/先验，因此经验变化不能隐藏在“冻结”标签下。

保留测量在同一目标下增加预先声明的空闲/其他输入间隔，再恢复并重复相同测量；记录间隔本身是否学习。恢复复测要从同一持久点比较原继续体与恢复体的确定性动作及状态，且只能一个写者持有主体存储。冻结、干扰间隔和恢复复测均有有限预算，不无限延长到成功。

不预设任意“准确率超过某百分比即掌握”。有限任务的证据可表述为：在明确列出的全部测量输入/转移上取得理想 r=+1，恢复后结果相同；未全覆盖则逐项报告。此为有限域证据，不是所有历史、语言轮次或自主发言能力证明。

## 7. 自改发现的实际时间边界

现行grammar先按类别轮转，短码按node、learning_parameter、experience_program、prediction、selection、proposal、memory七类角色轮转。正式来源形状当前23类，add_node的自然槽为184*k+76；cursor873/874之后下一槽为996，分别需124/123次next_rewrite调用（包含起点）。这以形状不变、proposal未接管且学习布局允许为前提，只表示机会，不保证部署和接纳；不得手推正式游标制造增长。

以下是旧枚举实现的历史计算，保留用于解释原发现瓶颈，不能套到现行七角色轮转：当时节点 N=16、数值参数 P=2402，短码角色总数 T=N+P+4=2422。selection 的零基 slot=N+P+1=2419。短码走 cursor=4k+2，因此 selection 首次角色位置为 4×2419+2=9678，距离当时 cursor=841 为 8837 个游标增量；从841调用到处理9678包含两端需8838次机会。

显式节点流有 98 个原子。最早单指令节点动作 emit（action.write.bit.0，默认零寄存器）的 local rank=80，节点0对应 cursor=4×((2×80+1)×2422)+2=1559770，程序含 halt 共2条。它输出0，不等于学出目标策略。presence 零输出 emit 的 rank=96、cursor=1869786，同为2条。

常量静默端点的一个有限见证为 `const r0,-1; emit action.write.present,r0; halt`，正文长度2、总3条；其 local rank=9554，节点0 cursor=185127994。此为该常量程序的精确位置，不是最早负输出程序：读取当前为负的感觉值可更早产生负值。上述短程序执行本身低于当前每个节点/默认规则的 VM machine_fuel=64，发现游标却可能很远。selection 规则的独立 VM fuel 为 max(64,256)=256；64 和256均不是整个动作选择中512次宿主数值预测的资源上限。不得移动游标挑出正确程序作为自然发现证据。

以上旧位置依赖当时角色集和短码枚举，不是现行上界。字节枚举、其他节点位置及语法候选是其他通道，不能据单一路径下界断言所有发现都需这么久。公平枚举保留有限见证、累计机会、容量和持续有效上下文等前提，不承诺任意有限课程内必发现。

C0/C1 的普通学习不要求先改写，出生探索可由selection透传、覆盖或主动请求。普通内部试用按同经历比较结算；仅显式严格认证仍需当前授权目标、有效因果模型及预算内L_new>U_keep的实际证据。

## 8. 本轮有限交付与训练边界

当前已实现授权/提交分离、有限历史目标原子交接、同定义调度、恢复/退出完整核验与循环增量核验、末题与完成重取恢复、真实反馈探针，以及 measure_presence_curriculum 隔离比较。评估只读来源目录，按第 6、13.6 节归档并派生独立存储；无 sink CharacterOrgan 使用相同输入表、完整轨迹共 2N 次 receive/tick(learn=False)，已提交前缀恢复时不重复调用。每步核对数值参数、规则、节点程序、learning_program、配置、search_cursor、rewrite_count 不变；经验、事件、器官和运行帧变化单列。训练 prior 原件保留且不用于评估调度证明，副本不回流。

本次教师存储与评估设施检查为 93 passed、exit 0，见 work/presence_efficiency/20261106T094237345031Z_targeted。历史回执 work/presence_closure/report.md、final_evidence.json 的初次集成 40 项及后续相关 7 项分别保持原范围；两次集合有重合，不相加。该历史轮次沿用容量 19 项，不等于本次或全项目容量保证；当前具体评估路径另用资源计算和实际容量记录核对。

初次工程实施的历史样例来自测试出生主体：C0 两题同目标冻结轨迹均分不变；C1 五题均分从 0.15820915427215887 降至 0.02438409857162771，差 -0.13382505570053116；有输入改善而空条件退化，不能称整体学会。默认梯度/实际逐坐标吻合，独立样例有 2 项裁剪，说明执行机制而非能力改善。未运行带干扰间隔的长期保留或通用迁移实验；C0→C1 是目标转换，不作同目标遗忘结论。

完整冻结经验接口仍未设计或授权；自主记忆/表示/学习组织整体成长、通用 通用智能、一般部署物理安全与硬实时仍保留原范围。此前工程收口时正式 work/character_subject 的 55 文件长度/SHA-256/修改时间与接单基线一致，未调用其 restore_latest；这是历史工程保护记录，不覆盖后来按用户授权进行的 C0。工程收口本身不自动放行正式训练。

容量边界：Runtime 的 `_commit`、`save_checkpoint` 和 `restore_latest` 使用 `schema.capacity_contract()`。低层通用 `CheckpointStore.save/commit/snapshot` 不接收 Runtime 合同，也不自行拒绝 Runtime 超限状态；直接调用这些通用 API 写入的状态仍须由 Runtime 恢复入口检查。容量回执不声称低层通用存储 API 受 Runtime 容量合同约束。

## 9. 下一段教学执行卡：先控制发声，再辨别条件

安排日期：2026-11-06。教学卡制定时的只读起点为正式主体 step=5168、rewrite_count=2，presence 教师账本尚不存在；C0 首个窗口从该真实起点执行后推进到 step=5200。原始请求、精确起止 artifact 及一次比较均已保存，当前身份和结果见 STATUS 第 1–2 节。当时源码按 presence_closure/final_evidence.json 的 12 项清单核对一致，该历史清单不覆盖后来教师/评估设施修补后的源码，也不把工作区实现误写成 HEAD 中已有的实现。下表保留实际使用的安排，C1 仍需满足转课条件。

| 项目 | C0 首个窗口 | C1 首个窗口 |
|---|---|---|
| 教什么 | 固定输入时控制自己保持静默 | 有输入发声，空输入静默 |
| 主体 root | D:/幻梦/work/character_subject | 同一主体接续，不重新出生 |
| phase / run_id | C0 / presence-c0-001 | C1 / presence-c1-001 |
| max_interactions | 32 | 32 |
| resource_limit | 字符串30.4（历史C0） | 字符串9262.4（历史同步搜索C1） |
| authority / grant | owner / 0 | owner / 0 |
| 输入和目标 | 32 次 [65]；t=-1 | [65] 或 []；t=保存观察的 read.present |
| 真实反馈 | r=-实际 write.present | r=t*实际 write.present |
| 启动顺序 | 首先执行，完成后做同目标前后比较 | 仅在第 11 节转课条件满足后执行 |

**为什么先学这个：** 第 2–4 节已从当前规则和参数路径推导出 write.present 可以受默认反馈更新影响；它没有被旧 selection 的最低位恒等式封死。教师只给输入和评分，动作仍由同一 Core 经 Gate、Organ 执行。不装入静默策略，不改学习率，不改选择规则，不移动搜索游标。

**为什么是 32 次：** 这是首个有上限、可逐条审查的观察窗口，是教学安排选择，不是从收敛定理推得的学会次数。当前节点状态会变化，不能用单次 ΔB 线性外推第几次必学会。完成 32 次后按实际端点分流，不无期限加课。

**原无搜索C0卡的费用与窗口（历史口径；现行内部试用按顶部合同，window=6N）：** 当时 tick_cost=0.25、action_cost=0.05、动作通道数=9。一题 tick 与 feedback 共两次 tick_cost，动作执行计九个通道，因此一题为 2×0.25+9×0.05=0.95=19/20；32 题上限为 152/5=30.4。历史授权 goal window=4×32=128，FutureQuantum opportunities=min(3×32,256)=96。96 是有限证明机会设置，不等于已做 96 次证明或已证明必学会。现行课程还按实际状态计候选安装与同经历对照费用，不沿用旧同步证明预留。grant=0 表示不追加余额；resource_limit 不能省略为默认 0，否则入口会因本批支出上限暂停。这些是运行时逻辑费用，不是墙钟耗时、API 费用或训练速度承诺。

**默认条件表与显式C1题表：** 未传payloads时，_presence_conditions的C1前五项为[True, True, False, False, True]，其余截取重复的[True, False, True, False]；N=32时有输入17次、空输入15次。显式传入C1 payloads时，可保存不同的有/无输入次序，conditions严格从该完整表计算，模型调度、实际输入、评分和恢复使用同一张表，不能在恢复时临时改表。C0仍只接受非空单字节输入。默认表是确定次序，不等同未见次序的迁移测量。

C0→C1 明确改变有输入时的目标：静默变为发声。因此先保存 C0 的同目标结果，再转 C1；不把 C1 覆盖 C0 的相反行为叫作同目标遗忘。

## 10. 现有入口的具体操作与恢复

### 10.1 执行前只核对会改变本次结果的事实

执行者在 D:/幻梦 工作目录使用项目既有 Python 环境。先确认同一正式目录没有其他写者、当前源码仍与本次获准来源一致、当前主体和课程账本符合预期；已有新运行时以真实账本为准，不能回滚到本节快照以凑起点。源码变更须先说明对合同的影响，不能仅编辑已保存摘要。首次正式运行将写入授权、训练和检查点；这与本次文档整理的只读核对不同。

presence 课程使用下列 Python API，不是 CLI 的 --task presence 或 --phase 选项。另有 `life --checkpoint-dir ... --opportunities ... --resource-limit ... --trial-feedbacks ...`，只为已有主体提供有限内部计算与成长机会，不给器官下动作、不伪造评分、不充值。下列保留历史 C0 独立调用片段；既有结果按第 10.4 节读取，不能为查看结果重新训练或重复测量。新课程须使用新的源码绑定请求与显式资源上限，不直接重放历史卡。

### 10.2 C0：训练一次，再隔离比较同目标端点

~~~python
from scripts.teach import run_presence_curriculum

result = run_presence_curriculum(
    'D:/幻梦/work/character_subject',
    phase='C0',
    max_interactions=32,
    resource_limit='30.4',
    run_id='presence-c0-001',
    authority='owner',
    grant=0,
)
print({key: result[key] for key in
       ('run_id', 'status', 'stop_reason', 'next_index', 'spent')})
if result['status'] != 'completed':
    raise RuntimeError('课程未完成；保留账本并按停课原因处理，不转 C1')
assert result['next_index'] == 32 and len(result['rows']) == 32
assert result['current'] is None
~~~

训练入口已经持久化请求、首次授权回执、逐题记录、探针及精确训练起止 artifact。不要另造一套状态保存接口。随后在独立调用中测量：

~~~python
from scripts.teach import measure_presence_curriculum

report = measure_presence_curriculum(
    'D:/幻梦/work/character_subject',
    run_id='presence-c0-001',
    output_dir='D:/幻梦/work/presence_learning/presence-c0-001/measurement',
)
print(report['mean_score_delta'], report['source_unchanged'])
print({name: endpoint['ideal_endpoint_count']
       for name, endpoint in report['endpoints'].items()})
~~~

输出保存在指定目录的 measurement.json，前后副本位于其 before/after 子目录。测量函数要求 output_dir 尚不存在；已完成就直接读取该回执，核对 run_id、contract_digest 与课程账本，不重测。目录存在但没有完整回执时保留现场并检查失败原因，不能删除后假装首次执行。

### 10.3 C1：满足转课条件后才执行

C0 工程记录有效，且同目标 after 的 32 个测量点全部为理想静默端点，才进入这张执行卡；若 before 已全理想，只记原有行为达标，不声称 C0 新学会。C0 未达条件时按第 11 节处理，不自动运行下列代码。

~~~python
from scripts.teach import run_presence_curriculum

result = run_presence_curriculum(
    'D:/幻梦/work/character_subject',
    phase='C1',
    max_interactions=32,
    resource_limit='9262.4',
    run_id='presence-c1-001',
    authority='owner',
    grant=0,
)
print({key: result[key] for key in
       ('run_id', 'status', 'stop_reason', 'next_index', 'spent')})
if result['status'] != 'completed':
    raise RuntimeError('课程未完成；保留账本并按停课原因处理')
assert result['next_index'] == 32 and len(result['rows']) == 32
assert result['current'] is None
~~~

完成后另行调用 C1 的同目标测量：

~~~python
from scripts.teach import measure_presence_curriculum

report = measure_presence_curriculum(
    'D:/幻梦/work/character_subject',
    run_id='presence-c1-001',
    output_dir='D:/幻梦/work/presence_learning/presence-c1-001/measurement',
)
print(report['mean_score_delta'], report['source_unchanged'])
print({name: endpoint['condition_means']
       for name, endpoint in report['endpoints'].items()})
~~~

### 10.4 中断与完成取回

- 中断后使用同一 run_id、phase、max_interactions、resource_limit、authority、grant 调用原入口。不能换 ID 重抽条件、加大上限或偷偷补余额；请求和首次授权回执已有持久绑定。
- feedback 已提交时只补行记录和测量回执，不重复 tick、动作或学习；unknown pending 保留并暂停，由现有对账路径处理。
- resource_limit 暂停先读取 spent、实际余额、next_index、current 和原请求。原参数下已无资源余量时重复调用不会解决问题；必须报告实际约束，不能把暂停改写为完成。
- 课程完成且主体仍处于其精确端点、源码仍匹配时，入口可核对后取回同一结果。主体已推进或源码变化后，用 `_load_presence_progress(root, run_id)` 读取原逻辑账本及 artifact；不要重调旧训练 run 来取历史结果，也不能改写旧源码摘要让它通过。
- 保存原始错误、请求、探针和 artifact；不通过删账本、重建主体或跳过一致性断言修复运行。一次获准的运行和一次完成后的隔离比较足够，不因结果不好重测至成功。

### 10.5 报告必须从真实字段计算

运行先核对 status=completed、next_index=32、rows 长度32、current=None、全部已结算且 ID 绑定有效，再读 spent、change、training_start/training_end。completed 只表示有限课程结算结束。测量先核对 source_unchanged=True 和相同 contract_digest，再读 endpoints.before/after 的 mean_score、mean_prediction_error、emitted_count、silent_count、ideal_endpoint_count、condition_means，以及 mean_score_delta。训练 rows 的 condition 是 input/empty 字符串；测量 rows 的 condition 是布尔值，condition_means 的键则是字符串 True/False，三者不要混用。

C1 的总均分按真实 17/15 权重计算：μ=(17μ_input+15μ_empty)/32。可另报等权两条件均分 (μ_input+μ_empty)/2 说明分布影响，但不能用它改真实反馈或覆盖原均分。四种转移的得分取每对相邻输入中后一步的 score，分组总计31项；首项没有前驱，不硬凑32项。以下代码只读取已经生成的回执，无项目导入、恢复或重测：

~~~python
import json
from pathlib import Path

path = Path('D:/幻梦/work/presence_learning/presence-c1-001/measurement/measurement.json')
report = json.loads(path.read_text(encoding='utf-8'))
assert report['run_id'] == 'presence-c1-001'
ledger_path = Path('D:/幻梦/work/character_subject/presence_curriculum_progress.json')
ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
assert report['contract_digest'] == ledger['runs'][report['run_id']]['contract_digest']
assert report['source_unchanged'] is True
for label in ('before', 'after'):
    endpoint = report['endpoints'][label]
    rows = endpoint['rows']
    means = endpoint['condition_means']
    assert len(rows) == 32
    groups = {key: [] for key in ('++', '+-', '--', '-+')}
    for previous, current in zip(rows, rows[1:]):
        key = ('+' if previous['condition'] else '-') + ('+' if current['condition'] else '-')
        groups[key].append(current['score'])
    print(label, {key: endpoint[key] for key in (
        'mean_score', 'mean_prediction_error', 'emitted_count',
        'silent_count', 'ideal_endpoint_count', 'condition_means')})
    print('balanced_condition_mean', (means['True'] + means['False']) / 2)
    print('transitions', {key: {'n': len(values), 'mean': sum(values) / len(values)}
                          for key, values in groups.items()})
~~~

机制解释使用训练行已有的 saved_context、probe 和 measurement：probe 包括 formula、y、r、a、B、delta、expected_delta_B、clipped_coordinates；默认公式生效时 measurement 包括 status=measured、actual_delta_B、actual_coordinates、parameter_delta。历史前探针缺失记 historical-pre-feedback-probe-missing；自定义公式记 custom-not-applicable。不要杜撰 formula_verified 字段，不把缺失探针补算成历史实测。

## 11. 看完一段以后怎么决定

| 已有记录支持的结果 | 结论和下一步 |
|---|---|
| 绑定不符、结算不完整、资源暂停、未知外部结果或写入失败 | 停在原请求和原证据上，按具体错误定位。不得以继续训练掩盖工程错误，也不得标记学会 |
| 工程完成，但 after 均分不高于 before，且仍有不理想端点 | 如实记本窗口未改善或退化。先用现有逐题探针和前后轨迹解释，不能据参数变化宣布学会或无限加课 |
| 总均分上升，但一条件改善、另一条件退化 | 分条件报告，不能判整体条件能力成功；结合各条件和转移的实际动作、预测与参数投影定位 |
| after 的32个测量点全部 score=1 | 仅认定该明确列出的有限轨迹达理想端点。C0 可转 C1；C1 进入同目标保持和变化次序迁移安排，不跳到语言数学 |
| before 已全部 score=1，after 保持理想 | 认定已有行为在该轨迹上保持，不称本批新学会；满足相应转课前提 |
| after 有局部改善但未全部达理想 | 记录改善的输入/转移范围、失败项与机制解释。先确定下一有限窗口要回答的问题，再定课数和预算，不自动续训 |

解释不改善时，只沿已有实际数据分析：逐题 r/y/a/h、真实候选分数、参数增量、裁剪、条件次序与前后状态。第 4 节 ΔB 只对保存 h 的局部更新成立，不能用它替代下一步真实状态和输出。数值参数变化、经验变化、动作变化、前后表现分别报告；只观察到其中一项，不能填满其他结论。

当前比较冻结数值参数、禁止改写，但经验仍在线变化；它能比较两个精确端点在同一有限输入表上的行为，不能分离纯参数因果，也不能证明未见输入、未见次序或长期保留。运行通过不等于理论所有前提、完整自主组织或通用能力均已完成。

## 12. 后续教学路线与实质缺口

1. **C0 固定条件静默 → C1 条件发声。** 使用本文件已实现入口与上述执行卡。两段之后先依据实际结果判断，不预填成功。
2. **同目标保持与变化次序迁移。** C1 有限轨迹达标后，才制定有限干扰间隔、原继续体/恢复体比较及不同条件次序；明确每次间隔是否学习。这一扩展课程尚未实现或取证，现有固定 _presence_conditions 不支持任意次序，不能靠换 run_id 宣称换了考场。
3. **可达的字节控制与序列。** 先从当时真实 selection、节点覆盖、动作通道和学习路径重新确定哪些目标可达。当前最低位恒等式仍成立时，不继续 XOR-1 不可达刷题；若需要结构改写，必须通过原有自然提案、真实证书与提交路径，不手工安装答案或挪游标。
4. **语言与数学。** 只有前置感知、动作、顺序依赖与合法学习路径有对应证据后，才按当前机制设计材料、评分、归因、资源和泛化测量。现有 C0/C1 不是语言/数学训练入口，不安排直接灌大量资料并宣称必然形成这些能力。尚无可以据此推算追赶现有模型日期的吞吐和能力增长证据。

自主记忆、表示及学习组织继续按 THEORY_ALIGNMENT_PLAN 第 4.4 节保留为实质目标：写清核心能读写什么、哪些组织可替换、证书与迁移怎样约束、失败怎样处理。已有 retained_context 可读和本次基础课均不等于该目标完成；教学顺序不缩小总纲，也不通过增加外置智能角色补齐缺口。

文件与历史证据按 FILE_INDEX 管理，正式主体保持唯一。新结果更新 STATUS 的实际事实与本课程相应记录；原始理论和旧回执不因新课得分变化而改写。

## 13. C0 全字节输入窗口与三个终点测量（2026-11-06）

本节由用户在 C0-001 实测之后明确安排并授权实施与训练。保留现有核心、学习率、预测/选择/感觉/反馈学习机制，只扩展教师输入表；删除这份表仅减少经历，不改变一个核心成长的架构。感知仍经 CharacterOrgan，评分仍为事后评价，答案与强制动作不进入核心；程序和结构仍属于原有可成长对象。本段明确 search=False，不代表已执行结构成长。后续成长机会仍须有明确预算、自然提案、证书检查和提交记录。

### 13.1 输入合同与恢复

run_presence_curriculum 和 build_presence_auth_request 新增可选 payloads 参数。不传时仍为原 C0/C1 的 [65]/[] 规则；传入时须为长度等于 max_interactions 的列表。C0 每项恰为一个 0..255 的整数，拒绝 bool、非整数、越界、多字节及空项；C1 自定义字节仍保持既有有/无输入次序。完整表深拷贝进请求，先验 receive 分支读取同一张表，contract_digest 和源码摘要共同绑定。恢复须传同一张完整表，不按当前进度重建、改次序或换 ID。

_validate_presence_request 据完整表重建预期模型；_validate_presence_progress 检查实际 input.accepted 字节、保存上下文的全部 8 条 read.bit.* 和 read.present，并保留原命令/评价身份及已提交反馈恢复语义。旧 presence-c0-001 请求、结果和 artifact 原样保留；新源码只绑定新课程，不能用旧回执声称新实现已通过。

### 13.2 正式执行卡

| 字段 | 固定值 |
|---|---|
| 主体与起点 | 原 work/character_subject，5200 步真实终点 |
| run_id / phase | presence-c0-002 / C0 |
| max_interactions | 256 |
| payloads | [[b] for b in range(256)]，顺序不可变 |
| 反馈 | r=-实际 write.present |
| 核心与搜索 | 学习率/选择规则不变；feedback(search=False) |
| resource_limit / grant | 字符串 243.2 / 0 |
| 正常步数 | 5200→5456 |

成本为 256×(0.25+9×0.05+0.25)=243.2。先集中完成输入表链路与一次相关验收，再执行同一主体。遇到合同不符、未知外部结果或未结算时保留原请求和现场，按原 ID 恢复；不自动补预算、放宽断言或重建主体。正式结果尚未执行时不得提前写入成绩。

### 13.3 一次集中终点测量

当前接口为 `measure_presence_curriculum(root, *, run_id, output_dir, payloads=None, endpoint="both", continue_from=None)`。默认 endpoint=both 保留同目标前后比较；endpoint=after 只采用训练真实终点，mean_score_delta=None。显式测量表另存 evaluation_contract.payloads、摘要和选取端点，不修改训练合同。测量表允许 1..256 个单字节或空输入，数值参数/程序/配置/搜索游标和改写计数固定，经验、事件与器官帧仍推进；不是全状态冻结。原失败评估的显式续接见第 13.6 节。

本次从同一 training_end 独立创建三个无 host sink 的评估体：a32=[[65]]*32、ascending256=[[b] for b in range(256)]、descending256=[[b] for b in range(255,-1,-1)]。各表只测一次，不调用学习 feedback，副本不回流。逐步记录真实动作、得分、预测与冻结投影，比较前后正式目录摘要，禁止重测至通过。

### 13.4 预测、实测与下一课程

用户提供的固定程序数值递推预测为：第 6 次首次静默，256 次中 235 次静默；终点的三个独立冻结轨迹分别 32/32、256/256、256/256 静默。它们仅是明确前提下的条件预测，保存在 work/presence_learning/presence-c0-002/prediction.json，不是正式训练回执。本次不重新执行用户报告的 15189 次固定 A 数值路径。实际动作、结算与测量另存；有分歧按现有预测覆盖的首个可定位位置分析，不改断言迎合预测。

本段达标要求三条终点轨迹全部取得理想静默端点；覆盖范围仅限这些明确有限场景。按用户“实际达标后再进入 C1”的安排，三条轨迹达标后从同一主体接续第 9、10.3 节的既有 C1 执行卡：presence-c1-001、32次、resource_limit=9262.4、grant=0（现行反馈搜索合同；已于2026-11-07执行），另立目标与课程合同，再做一次同目标前后比较。若未达标，保留真实结果和首个不理想项，不自动续课或重做核心学习算法。更后面的成长机会尚未规定具体预算，本次不自动启动。当前成绩统一在 STATUS，位置见 FILE_INDEX。

本次相关验收：新字节表用例及受影响的 presence 授权、恢复和测量用例集中执行一次，66 passed、81 deselected、43.49 秒，exit 0；原始日志和源码绑定见 work/presence_payloads_closure/acceptance.json。本记录是接口工程验收，正式训练与三条终点轨迹成绩另见 STATUS。

### 13.5 首次实际执行与评估容量中断（历史现场）

C0-002 已结算 256 次并保存 5456 步真实终点，事先给出的第 6 次首次静默、235 次静默与实测一致；A×32 完整测量通过。首次正序只完成前 61 个动作，第 62 个动作在 pending 保存前触发默认 32 MiB Runtime 编码容量拒绝；当时逆序未启动，三测门槛未满足。该历史状态与失败回执原样保留；当前正式主体及后续独立测量状态见 [STATUS](STATUS.md)，原记录见 [训练报告](../work/presence_learning/presence-c0-002/report.md)。

膨胀来自评估不做 feedback 时，future 因果请求反复保存增长的未评价上下文；不是核心参数或节点变大。训练先验在本测量中本来不作为证据，但其记账仍实际占用容量。正序副本和已接收 [61] 的位置原样保留，详细字节数、61 项实际动作、原始 traceback 和 source 不变核对见 [容量记录](../work/presence_learning/presence-c0-002/measurement_capacity_failure.json)。这属于执行前提未满足，不证明静默预测已被某个错误动作推翻，也不能计作完整 256/256 通过。

### 13.6 独立评估来源、派生与原生恢复

每份评估以 measurement_contract.json 绑定原训练 source manifest/digest、精确训练端点、当前 evaluation source manifest/digest、输入表及完整调用序列。旧训练来源保持原值；当前源码不同不通过重写历史合同解决。每个端点的 measurement_manifest.json 保存完整 source_state、source_future 和 derived_state 的不可变 artifact，声明允许的顶层差异仅为移除活动 future 和存在时的 growth_trial；原试用及其对照完整保留在 source_state，冻结评估不推进或结算试用。安装派生态后由 Runtime 原生恢复并核对精确相等。没有活动 future 时，exchange 直接调用原操作，不为未使用的因果日志重复构建请求；原有统一器官、容量门和学习路径保持。

新输出目录可显式传 `continue_from={"checkpoint_dir": 原失败评估目录, "receipt": 原容量失败回执路径}`，仅用于 endpoint="after"。读取原快照+journal和回执，核对原训练端点、课程摘要、已完成命令、已接收输入和冻结投影，保留来源文件清单与原回执字节，再在独立目录恢复。正序已有 61 个动作和已接收 [61] 时，只执行剩余 195 个 tick，不重新 receive [61]，也不重放前 61 个动作。历史预测若按原参数/上下文重算，明确标记 `legacy.receipt.recomputed`，不伪装成新调用的观测。

同一个新输出目录再次调用时，原生恢复其 checkpoint+journal并校验合同、冻结投影、逐题 artifact 和完整已提交前缀；只补缺少的本地记录或继续尚未执行的调用。input/action 已提交而进度未保存时同样不重放；未知 pending 结果暂停。逐步测量进度与正式主体隔离，旧失败现场不覆盖；接口存在或 93 项工程检查通过都不能替代最终完整行为回执。有限资源计算和实际测量结果统一见 STATUS。

上述合同已明确隔离评估记账与训练先验的边界。执行仍不自动扩容、不删除原始因果记录或 Core.evidence、不改冻结配置、不重置/拆段替代原轨迹，也不把正确前缀补为全程成功。已有 A×32 成绩和旧失败现场保留，不为查看结果重测。正式主体仍停在 5456 步，不自动追加训练。

本次两条完整评估已自然结束，正序与逆序各 256/256 静默、均分 1。正序最终前 61 行与导入 artifact 完全相等，新执行 194 次 receive、195 次 tick；逆序 receive/tick 各 256，均未调用 feedback、未触发容量拒绝。冻结投影、来源文件和正式主体不变，A×32 沿用原有效结果。仅认定第 13.4 节三条有限轨迹达到 C0 门槛；C1 尚未启动，后续仍按既有授权和单独课程合同执行。完整数值、耗时与证据入口统一见 STATUS 第 1 节，不把存储体积比、工程检查或这三条成绩推广为一般学习能力。
