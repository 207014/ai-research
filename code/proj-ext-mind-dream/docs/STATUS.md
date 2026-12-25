> **历史档案 · 非现行入口。** 冻结的历史状态汇编，含第 1216 拍及更早端点；不再另报“当前”。新端点只更新 README 的本轮结果并链接原始回执。 唯一现行入口：[README.md](../README.md)。

# 当前实现与证据状态

**当前唯一活体：1216 拍，4 颗细胞，1 条自环，无跨细胞神经线。** 源码 `489c956`。同一份 640 拍存档在新接触规律下连续生活 576 拍，无中断、重生或冻结分支；未再追加训练。唯一存档 `work/life/subject.json` SHA-256 `dab30015c99970f90d76308458750544cbadefe1e8c9d5dbca505e1660ac8959`。[原始回执](../evidence/local_contact_640_1216.json)。已做源码语法、差异检查与一次正式生活，未运行测试套件。

- **身份：**697 拍撤回 632 拍旧 B 出生，2 号退出。704 拍 `0 → 5、6`，928 拍 `5 → 9、10`，1072 拍 `10 → 14、15`，三次均为母 UID 退出、两个新 UID 进入。896 拍 6 号暂时退出，961 拍撤销删除、原 6 号返回，不记作分裂或学会补位。
- **实际可传什么：**终点 6 号接线索、指令；15 号接左右动作口；14 号接结果口。6 与 15 表面相邻，唯一神经线却是 `6 → 6`，故没有从 6 到 15 的神经传信路径。器官接触差异是人定义的身体条件，不是细胞已学会分工。仍为整拍推进。
- **实际行为：**本段左右正确 71/144（左 33、右 111），不是改善对照。71 对同线索反指令里 19 对换边、9 对两次都对；两次均非随机探索的 26 对中仅 1 对两次都对。文字 182 次发声，2 次加速、180 次停顿；未证明理解文字或稳定按指令换边。

### 以下为 640 拍及更早的历史端点

**唯一活体已存至第 640 拍，未启动后台长跑。** `f4523a0` 从零出生，首次运行因一条同步预测规则超过单拍预算暂停，最后完整存档为 576；`27c73d3` 让同一条生长语法按实际预算生成可完成的通道组，在同一存档续了余下 64 拍。没有另生、冻结副本或额外重考。[首次运行原始回执](../evidence/local_birth_640.json) · [恢复回执](../evidence/local_birth_resume64.json)。唯一主体 `work/life/subject.json`，完整且世界时钟为 640，SHA-256 `8ba219474e90da13e2050092a33955460fd81ea3c3d093499bb19dbc2d0d2a9a`。

从一个始祖、零预接边到两个节点、零条边：80 次局部机会，45 次发起；第 632 拍节点 0 分出子节点 2，出生试用到第 696 拍才到期。640 拍内左右行动 159 次（左 111、右 48），结果正 69、负 90。文字流消耗 410 字节，230 次发声导致停顿，主动加速 0 次。这是一次生活的行为记录，不是盲测、迁移或学习改善的成绩。只提交源码后运行，没有执行测试套件。

**2026-11-18 唯一主体、新生规则。** 在 `main` 上更新种子。新生默认 1 节点、0 条预接边；原来的 16/32 是旧版本的初始条件。正式入口 `scripts/world_live.py`、唯一存档 `work/life/subject.json`。旧 130000/130640/130784 端点及冻结文件已移动到 `work/archive/pre-local-growth-20261118/`，不再续跑。旧成绩不转给新生命。

这次同时改了：生长机会轮到局部，由节点的活动变化、实际到达的近期信用和探索决定是否发起；能分裂自己、编辑自己或相连部位，仍共享通用语法和政策。分裂记父节点分给孩子的份额，撤回只归还这笔份额，不撤销期间的学习。该比较是**现在取消这次分摊**，不是重构“从来没有分裂”的另一生。程序不读原偏置时，可对它真实输出的偏置作有限尝试，仅在有实际读出和后果时学习。输入静默现在按连续无输入心拍计时，与自己发声分开。神经前向仍按整拍推进。下列 C17 及更早记录保留其当时口径。

**2026-11-18 方向更新，仅改规矩。** [发育边界](PROJECT_CHARTER.md#数字生命发育边界)要求区分“在一处发生”和“由这一处发起”。以下是按 C17 [源码](../seed/core.py)读出的现态，不是新实验：

- **出生和分裂：**`CoreConfig.initial_nodes` 默认 16，构造时一次建立这些节点，不是观察到一个始祖分裂成 16 个。`rewrite_candidate` 的 `add_node` 保留父节点，另添一个有独立标识的子节点：复制父的当下状态和程序，部分权重继承带小变化，部分输出权重由父子分担。不是一次换掉所有节点。
- **感受和发起：**`state_step` 让每个节点面对传入的同一组观测，用各自的输入权重和邻居上一拍的活动更新。输入反应可不同，但不是各处独立异步发育。`develop` 仍可用全身误差变化提前返回；通过后由核心 `draw_rewrite` 抽改法，新增节点的父选自提案。局部能被改，尚不是局部自主发起。

本次没有改运行代码、运行主体或存档，也没有新增能力成绩。最近一次实际对照如下。

**2026-11-18 C17：工程已提交，能力放行未过。** 同一第 130640 拍存档分为学习和冻结两份；各生活 144 拍，新题各答对 **18/36**。线索在眼前、隔一次干扰、隔两次干扰均为 **6/12 对 6/12**。在 8 对两次都按目标作答的题中，指令反过来，两份副本都 **0/8** 次正确换边。学习使两个题组的整体选边不同于冻结，没有使同题组的选择跟随指令。比较时不再误写主体的经验表；慢起效的写入改动按真实后续经历评；迟到的收益可决定原部件留撤。此次只试过一个门控权重又撤回，没有自然发生新的记忆写入试用。正式 130000 拍主体未作为本轮读写端点，隔离续点为 130784。源码 `6078d57`（含 `728ddd4`）；[成绩与工程检查](../evidence/c17/RESULTS.md) · [逐题原始回执](../evidence/c17/pilot.json) · [完整路线与红线](LIFETIME_SOLUTION.md)。

## 历史记录（以下版本不是当前运行状态）

**2026-11-18 C16：隔离副本完成 130000→130640，正式主体不变；未过能力放行。** [本次回执与下一步](../evidence/c16/RESULTS.md) · [最终目标实施方案](LIFETIME_SOLUTION.md)。未见行动 32/64，同寿命冻结 32/64；按目标选择的 44 次从全左变全右。替换早期线索后，作答时内部状态仍有差别，16 对皆未改变预测排序。新卷三方整段均未答对；本次封卷登记为已用。正式同一生命最初 130000 步存档的 SHA-256 复核不变。下文 C14/C15“零污染”和 C15“参数信用等于实际收益”均已撤回；旧数字保留为历史材料。

**2026-11-18 C15 远端收益延迟回灌＋判官加样本（外援，319 绿 0 跳，长跑续接中）。** 核实他审“connect 远端收益测不出”为真（B7/L4），但其“试用窗拉到 512/线虫 25 边每节点当规格/甩三条路线给 owner”被否。根修：①延迟信用账本——中性自由容量保留后继续累计 512 步内真实挣得的信用，期满 `tanh(4·acc)` 回灌家族 delta 与政策 h（不罚中性、不手抬家族、无数量帽）；②held 整句窗口 40→200（同池同窗加样本，SE ~0.047→~0.02），遥测加 edges 与聚合 held。守护测试钉迟到收益回灌。长跑在下一存盘点停、从存档以新码续跑（连续不重置）；能力不声称。

**2026-11-18 C14 生命态一体成型（外援；主体 9 万步存档未动，新世界段 93000 步）。** 一次批次装上全部总纲§4/§10 合规缺口：时间通道（read.clock/read.silence，无人喂也感知时间并内部演化）＋闭环世界（输出对上→故事加速、答错→停住、沉默→时间流逝）＋自主心跳连续生活（可墙钟节奏）＋整句判官（先活上下文再量答案窗）＋三池零污染考卷＋冻结孪生/n-gram 同场＋过程指标（agency/silence/保持探针）＋功能等价假设合并压缩＋每心拍算力预算（资源调度非数量帽）。回归 **318 passed / 0 skipped**；闭环冒烟 3000 步 completed，每步 48→45→47ms 平（不随寿命涨），agency stalls 187→604（闭环生效），held 整句 subject 0.125→0.05 vs 冻结 0.125 vs n-gram2 0.36——**不声称能力**（3k 步太短、结构仍 churn）。证据 [life_smoke.log](../evidence/repair_20261117/life_smoke.log)、[pytest.txt](../evidence/repair_20261117/pytest.txt)、[C14](COMPLETE_MODEL_BLUEPRINT.md)。正式闭环长跑其后启动。

**2026-11-18 C13 局部凋亡根修 + 隔离研究（外援，主体存档未动、训练仍暂停）。** 92141 步 PAUSED 的根因经时间线取证确认：暂停运行的是 `353525d` 代码（core.py:516 全局 `raise ValueError("node N computation returned Invalid")`，当时无局部凋亡），PAUSED 字符串与该 raise 逐字吻合；他审拿修后代码解释修前暂停属时间线错位。根修三处：①`state_step` 局部非法/非法输出→该节点回出生律＋局部凋亡/强制撤回，**整体不停机**（数字生命：局部坏局部死）；②钳位改精确分数比较（`_clamp_unit/_clamp_range`），修掉“位容量内但超 float 范围”输出导致的 OverflowError 全身停；③`_grow_program` 记忆反馈存入前过 tanh，生成程序全域合法。守护测试复现无界乘法反馈吹爆位容量仍继续活。回归 **313 passed / 0 skipped**（[pytest.txt](../evidence/repair_20261117/pytest.txt)）。隔离研究（克隆，不碰主体，[research_isolated.json](../evidence/repair_20261117/research_isolated.json)，脚本 [scripts/research_isolated.py](../scripts/research_isolated.py)）：**误杀存在首证**——2000 步平行臂回收 1 件、禁回收臂该件终身信用>阈值（n=1，不外推比例）；**真 held-out**（24611 条互斥未見条目）主体整字节 0.1460/整字 1/707 vs 冻结孪生 0.1279/0 vs n-gram2 同前缀预算 0.3809/0.0863；算术 37 题主体 0/冻结 0。结论：经历真实改变她（胜冻结），但远未达笨办法、整字/算术泛化未成立。下一步方向级建议＝极小闭环世界（她的输出真实决定下一输入），待 owner 拍板；训练恢复亦待 owner 发令。

**2026-11-17 C12 全链路接线与热路径一体修复（外援接手，未启动正式长跑）。** 预测/纠错/选择共用同一份输出（预测规则增益钳 ±1）；自改局部原子提交且联合提案全族进试用；UID 座位按真实后果 Δ 采样；经验记忆归 core 唯一持有、单遍 prequential 刷新、无 2% 隐式帽、删除统一审批、特征单次解析 + VM 无状态只读求值；RTRL 资格迹普通频带保持原生 2D `np.ndarray` + 即时学习零深拷 + Numba 保序点乘 + 轻量反事实克隆（与旧核 IEEE-754 逐位相等，wide 大数路径保真）；shell 持久化教材 progress，续训不重喂；build_world 三独立池，旧 val 仅 selection；评测克隆（含 `SeedLearner.predict`）冻结；清理全部残留跳测与依赖声明。全套新种子回归合并 **311 passed / 0 skipped**（16.67s），原始输出 [evidence/repair_20261117/pytest.txt](../evidence/repair_20261117/pytest.txt)；独立批评两轮复核干净（P1 钳位已修、无精度分叉/状态泄漏，评测克隆共享记忆守护测试已补）；经验程序补贡献门控遗忘（比背景差/全程无效过年轻窗口经同一审批淘汰，非数量帽），2000 步寿命稳定性晚/早比 1.027；多规模自主单步耗时实测（`scripts/measure_speed_curve.py`，落盘 [speed_curve.txt](../evidence/repair_20261117/speed_curve.txt)）：`n=16` **6.51 ms/步**（较提速前 ~156.9 ms/步快 24×，晚/早比 0.849）、`n=32` **9.67 ms/步**（晚/早比 0.974）、`n=64` **27.51 ms/步**（快 7.4×，晚/早比 0.817）；Python 拷贝/转换与 VM 解析瓶颈已消除，全矩阵 RTRL 在超大规模固有 $O((E+CN)n^2)$ 编译内核复杂度如实保留；短程冒烟 60 步 completed/evaluated（[smoke.txt](../evidence/repair_20261117/smoke.txt)），**不声称学习泛化能力**。历史 `1d9ea6b` 提交信息“泛化涌现”降调：gen_probe 0.15 接近机会水平、无强盲基线，未证泛化。详见 [COMPLETE_MODEL_BLUEPRINT C12](COMPLETE_MODEL_BLUEPRINT.md)。以下 2026-11-09 及更早记录为历史范围，不代表当前 seed 包状态。

**2026-11-09 默认学习饱和根修已完成，未追加正式训练。** 感觉与评分共用的默认梯度改为有界预测的交叉熵梯度delta=actual-prediction，并按联合读出特征的精确平方范数换算步长；不再乘会在错误饱和预测上归零的因子，不增加梯度下限或生长门槛。使用第7792题真实反馈前的保存情境作一次原生学习计算，评分0.75、预测1时，误差信号由0变为-0.25，读出由22.7262117959降至22.4874119753；原参数裁剪仍按既有规则生效。相关154项检查覆盖通过：集中153项通过，另1项旧夹具经原HEAD确认即已错误，改为核对实际严格认证候选后定向通过；另核对8项精确预激活偏导，未重复全量。感觉/评分统一更新，自改学习的组合、完整替换及set.i优先权保留；MAE记录和成长比较口径不改。默认学习语义绑定rule_call_contract version=4，旧证书不跨语义复用，状态schema与参数地址不变。正式主体仍为7792步、18节点，参数、经历、余额及既有成绩文件未写入。见[修复回执](../receipts/learning_saturation_20261109.json)与[真实情境计算](../work/learning_saturation/20261109/actual_update.json)。

**2026-11-08 学习组合语义根修，未追加正式训练。** 批次004已于北京时间06:14:50完成，同一主体6512→6768步，动作判断正确225/256（87.890625%）、满分222/256，有输入115/128、空输入110/128；节点17→16。四段64题正确数为57、60、58、50。最后14道错题中，6道为候选试用答错而同输入旧结构答对，4道为探索率改至0.4后的出生采样覆盖正确基础动作，4道为原策略在有输入→空输入切换时出错。本批44个候选记入尝试，28个保留：26个分数与损失全打平，2个只降低预测损失，均没有提高各自窗口的教师分数。原始成绩见[正式结果](../work/presence_learning/presence-c1-batch-004/result.json)。

本批在用及试用学习程序都未输出learn.default，原默认值0关闭了出生梯度；评分阶段程序读取缺失感觉误差并按0写入单个输入权重。199次无结构切换测量的发声直接/条件作用权重均无反馈变化。现已将学习调用改为默认组合出生梯度，显式learn.default<=0仍可完整替换；set.i在梯度后执行，保留参数写入权。规则调用合同升至version=3，旧严格证书不跨合同使用；不改正式主体程序、参数、搜索游标、课程及历史回执，不添加生长门槛。针对性验收集中一次通过69项（10.49秒），覆盖短码生成/恢复后的评分梯度、显式完整替换、现有Core学习、生长试用、教师探针及证书上下文，记录于[学习组合修复回执](../receipts/learning_composition_20261108.json)。修复接通参数更新，不宣称已提高正式主体成绩。

**2026-11-08 01:56:16（北京时间），修后C1批次presence-c1-batch-003全部完成。** 原定004/005两个256题窗口均为completed，同一正式主体6000→6512步。实际发声/静默判断正确452/512（88.28125%），满分446/512，两项不混用。首窗口判断正确207/256（80.859375%），有输入123/129、空输入84/127；第二窗口245/256（95.703125%），有输入123/129、空输入122/127。第二窗口四段64题分别正确62、61、60、62次；课内主要改善来自空输入静默。节点16→17、累计改写计数74→161（包含试用，不能等同87次有效能力增长），search_cursor=1285。实际支出346542091/163840≈2115.125067，低于原总上限4096，grant=0；终点无pending_effect、halted或活动生长试用。本次只读取原始结果、账本和持久终点汇总，状态摘要与批次终点一致，未追加训练或隔离评估。见[正式完成结果](../work/presence_learning/presence-c1-batch-003/result.json)及[分段与终点分析](../work/presence_learning/presence-c1-batch-003/analysis.json)。

**历史恢复：2026-11-07 23:04 C1新批次从原断点恢复启动。** presence-c1-batch-003原进程PID34352于22:19:25因MemoryError退出；准确断点是145/512次已结算、step6145，满分107次、发声/静默判断正确109次（75.1724%），有输入71/73、空输入38/72，节点16、改写计数98。第146题的外部动作结果已持久化，恢复由原生reconcile_pending结算。Windows在故障前后记录虚拟内存不足；同一805662字节归档的两种解压读法均得到8563473字节、同一SHA-256，峰值约22.6MB，831MB格式上限不是实际预分配，故未据此修改源码。23:04:42以PID77628重新启动原runner，原run_id、输入表、两窗口各2048额度、grant=0、trial_feedbacks=4全部沿用，不追加第三窗口。原始失败保留；见[诊断与恢复回执](../receipts/presence_memory_resume_20261107.json)、[本次启动](../work/presence_learning/presence-c1-batch-003/resume_20261107T230441.launch.json)及[本次运行日志](../work/presence_learning/presence-c1-batch-003/resume_20261107T230441.stdout.txt)。23:07:16已确认恢复后结算至149/512题，发声/静默判断正确113/149，满分111次；进程仍在运行，错误日志为空。尚无本批最终成绩。

**历史：2026-11-07 生长评分根修，工程阶段未追加正式训练。** 旧结构在相同真实输入上离线选择动作，现有教师按同一评分规则给新旧动作评分；任务分先决定去留，同分再比较原预测损失。旧结构仍只学习主体实际动作、结果与反馈，不执行外部动作。比较分、动作及评价身份贯穿presence有限模型、持久回执和账本恢复；没有比较分的其他调用保持原预测损失判据，不宣称有任务成绩对照。生长入口、候选生成、普通学习和中性保留继续开放。

27项受影响定向检查的首轮结果为26通过、1失败，33.82秒。失败是新增恢复测试直接修改初始夹具后未保存快照，修正夹具后只补跑该1项，0.86秒通过；生产源码未因此修改，未重复全量。覆盖坏动作且等预测损失撤回、好动作且预测损失更高保留、同分中性保留、真实学习/单次外部动作、比较分恢复/幂等、C0/C1同评分规则及教师中断恢复。见[根修回执](../receipts/growth_task_score_20261107.json)及[工程报告](../work/growth_task_score/20261107/report.md)。这些是工程证据，修后主体能力没有新增训练成绩。

**512次正式C1训练已于2026-11-07 20:02:21（北京时间）结束。** 同一主体5488→6000步，节点16，累计改写2→74（含试用，不等于最终保留次数），search_cursor=1111，实际支出1863729823/1310720≈1421.9130119323731，grant=0。首窗口256题满分231；第二窗口满分118、实际发声/静默判断正确175。全批满分349/512（68.1640625%），按器官write.present>0发声的实际判断正确406/512（79.296875%）；两项统计不能混用。第二窗口有输入60/129正确、空输入115/127正确。原[完成结果](../work/presence_learning/presence-c1-batch-002/resume_attempts/3b57c8eedfdf4d388dc086f650fb4587/result.json)和课程账本保持原样。

第二窗口首次非满分为index10、step5755，空输入却输出write.present=0.08491265433349666。在其之前start_step5754的short-code试用于4次反馈后被中性保留，两边预测损失均为1374111905183402601/500000000000000000。由历史窗口起点Core确定性生成并匹配原operations_digest，恢复出的cursor1026候选是把state.0同时输出到8个位和write.present；这解释了行为改动能被原等损失判据漏过。历史计算与有限范围见[只读取证](../work/growth_task_score/20261107/historical_evidence.json)，未重跑原训练。

根修结束时，正式完整持久状态摘要为3783c51b54137e1b0d10783640cb443326fa45126b25b7442a169bd74b362694；活动试用start_step5998只完成2/4次反馈，工程阶段未主动结算、删除或回退它。随后新训练沿此来源继续，新机制通过新课程合同接入，不改写已完成课程。

**历史：2026-11-07 17:50 C1首窗口完成，第二窗口续训记录：** 原512次计划中，presence-c1-002已完成256次，正确231/256（90.234375%），有输入109/129、空输入122/127，分数和206，末尾146次连续正确；实际支出633.9543525695801，step5488→5744，节点仍16，累计改写2→30（包含试用，不等于最终保留次数）。当时第二窗口尚余256次。

首窗口结束时，活动生长试用只有2/4次反馈，普通反馈留下rewrite_due；原教师换窗口检查因此拒绝继续，原恢复进程已退出。现仅调整教师入口：活动试用允许随原生authorize_future交接，旧调度状态归档，同一试用继续接收新反馈；未完成decision、contract或严格证明候选仍按原入口处理。对应4项窄检查一次通过。17:47:58已启动新恢复进程PID69464；17:50:39读取时，第二窗口已结算1次且正确，整批累计257/512次、正确232次，错误日志为空。原窗口结果与失败回执保留，原输入表、额度和grant不变。最新恢复记录见[窗口交接回执](../receipts/presence_handoff_20261107.json)。

以下15时归档修复和早期运行记录均为历史时点，最终结果以上方512次完成记录为准。

**2026-11-07 C1批次故障修复与原断点续接：** `presence-c1-batch-002` 首次进程于北京时间15:00:01退出，原因是事件归档解压错误地受Core编码额度限制。准确断点为step5717、229/512次已结算、正确204次（有输入95/115、空输入109/114）、分数和179、16节点、累计改写25、游标1014。逻辑历史8,563,473字节超过8,388,608，但实际Core编码仅3,122,311字节；原失败状态的只读副本打包恢复后历史摘要完全相同。现已修复归档读取口径，并将无效学习提案解析后的提前返回改为继续已有grammar/short-code路径，不删除学出规则、不改游标安排。三组定向检查分别25、4、21项通过，未重复全量。修复和实际恢复记录见[收口回执](../receipts/growth_resume_20261107.json)。

15:36:52已启动恢复进程PID74356，从原第230题的receive阶段接续；15:39:09读到232/512次已结算、正确207次、分数和182.0，本次新增3条均已记录真实评分。原229条逐题前缀与原批次request/failure/run_training/progress文件摘要均保持不变，来源链已保存一次。原批次仍是 `presence-c1-002`、`presence-c1-003` 两个256次窗口，各resource_limit=2048、总上限4096、grant=0、trial_feedbacks=4，剩余27+256=283次；固定输入表和评价身份不变。前229条保留原源码来源，显式来源续接绑定断点状态、原合同、预算与修复源码。原request、failure、run_training及progress文件保留首次运行现场；恢复尝试另存在[resume_attempts](../work/presence_learning/presence-c1-batch-002/resume_attempts/)，当前精确进度读取正式主体的原生教师账本。不自动充值或追加第三窗口。

**2026-11-07 种子成长链工程更新：** 以 `a021a84` 为本轮基线，普通反馈完成真实学习后进入有额度的结构试用，不再同步等待未来收益证明。唯一对外行动 Core 继续经过原 Gate；同经历对照副本只接收主体已取得的数据。恶化或实际执行失败撤回结构，保留期间真实输入、动作、反馈、普通学习和费用；中性可保留但不称改善，试用均为 `certified=False`。显式 `search_once/commit_rewrite` 的严格证书及模拟 `_Cut` 保留。

本轮接通的具体路径：经验使用完整实际剩余额度并允许由 Core 决定有限有损删除；出生探索先产生可由 selection 程序覆盖的动作；固定 grammar 按类别轮转；试错统计进入同一 VM 的成长/资源输入；经验程序、世界模型来源及学习程序可以替换；`life` 为同一主体提供显式额度的内部计算机会，不伪造输入、评价或充值。节点/学习 VM 的 `Invalid`、`MemoryLimit` 进入真实失败撤回，`Timeout` 保持续算。后验缓存按实际 prior、journal 和被读取的历史前缀复用，恢复时仍核验缓存。

从正式来源只读取到 step=5488、16 节点、累计改写2、经验 updates=860、模型262141字节；旧经验额度262144仅余3字节，新代码按该状态算得524267字节。当前23类 grammar 的 `add_node` 槽为 `184*k+76`，cursor873/874之后的下一槽为996；这是形状不变、proposal未接管且学习布局允许时的生成机会，不保证部署、接纳或更强智能。unbounded 原始字节路径仍有逐符号 deepcopy 的旧成本，本轮没有用改变成功前缀或重放 callable 的办法掩盖它。

本轮只在 `work/open_growth/20261107/continuation` 安装正式来源的完整隔离状态，原状态精确相等，复制其53个被引用的不可变 artifact。已执行一次 `life` CLI：1次机会、额度1、实际支出3/4，think完成、未产生候选，step仍5488。6.6758秒包含恢复和启动，不能当作纯反馈耗时。本轮没有向正式主体训练或补预算。

隔离 C1 窗口 `open-growth-isolated-001` 已完成8次真实反馈，额度256、grant=0、trial_feedbacks=4，step5488→5496，经验updates860→945、编码262141→306836字节。节点仍16，累计改写2→4，其中一次学习程序试用经过4次反馈保留，另一次活动试用只取得1/4次反馈；不能把累计改写增加写成两次最终接纳。第一次对照/试用预测损失分别为2.5487546017121248/2.501024280854314，`certified=False`；本窗口正确4/8、均分0，未达到C1目标。实际支出43865827/1310720≈33.4669701，整个课程含恢复、授权、持久化耗时128.7033秒，平均16.0879秒/反馈。旧正式32题的22.2285秒/反馈仅并列参考，两者不是受控性能对照。逐题数据见[隔离实测](../work/open_growth/20261107/continuation_run.json)与[工程报告](../work/open_growth/20261107/report.md)。

隔离课首次请求在第一题前因旧有限模型只预期wait、但life实际执行think而被拒；按原接口显式归档关闭旧合同，保持step和余额，在同一run_id下替换仍未授权的请求后继续。未重放动作/反馈、回滚life或自动放宽模型，原失败见[授权来源调整](../work/open_growth/20261107/continuation_authorization_rebase.json)。8题结束后再作两处收口：默认预测同次选择复用固定点积，当前实际形状的该部分乘法865280→1690，浮点顺序、枚举及平局规则保留；活动试用换评分通道时同步对照的新增结果通道。8题来源绑定的是这些收口前源码，不能当成最终源码重训成绩。

相关路径已有298个不同用例的最后结果通过，41项未改序列/教师矩阵不重跑。最后两处收口的窄验收为首次2通过、2失败；失败来自新增夹具只按反馈项推断撤回、漏计此前真实感觉结果的损失，修正测试输入并明确总损失前提后，仅原失败2项通过，生产源码未改。没有重跑前两项或298项，也没有一次全量全绿声明。分阶段原始记录及最终源码绑定见[成长链回执](../receipts/open_growth_20261107.json)。只读重构的正式完整持久状态及最新metadata与来源精确相等，step5488、16节点、累计改写2、余额均未变；该核对不是对全部历史文件的递归摘要。

**2026-11-07 C1正式训练与一次比较：** presence-c1-001已完成32次结算，同一主体5456→5488步，search=True、grant=0，实际支出4138.4（上限9262.4）。训练32次全静默；隔离前后轨迹正确数15/32→16/32、均分−0.0625→0，预测平均绝对误差1.0158212106257078→0.13543955997631799。训练后仅第2项（index=1）有输入时发声，其余有输入仍静默，空输入全对。32次搜索生成16个候选、接纳0个，节点仍16、累计改写仍2；14次候选比较范围重叠、2次有不改善上界，15次记录proof-search-frontier。C1有有限改善但未达标，停在本窗口。隔离比较保持正式来源文件不变，本次未改生产源码或运行工程测试。详见[训练报告](../work/presence_learning/presence-c1-001/report.md)、[逐题及候选分析](../work/presence_learning/presence-c1-001/analysis.json)、[完整比较回执](../work/presence_learning/presence-c1-001/measurement/measurement.json)和[收口记录](../work/presence_learning/presence-c1-001/closure.json)。

**历史：2026-11-07 反馈结构搜索工程更新（C1训练前）：** AB/ABCD 与 presence 的模型和真实反馈统一为 search=True；序列保留专用 search_once，信息课程保留动作认证，二者 feedback(search=False)。当时反馈同步完成严格搜索，window=5N、一题准入预留289.45；这两项已由上方本轮工程替换为window=6N和实际学习/试用额度，不作为现行调度。接纳改写后的探针标为 structural-rewrite，不冒充纯梯度测量。完整历史检查输出保存在 [验收目录](../work/feedback_search/20261107T031734/pytest.txt)。该工程轮次未启动正式训练；随后获准C1的结果见上方。以下训练成绩与主体快照均沿用各自原始读取和实测日期。

**反馈搜索工程验收结果（2026-11-07，训练前）：** 全量仅执行一次，原始结果为 **503 passed、3 failed，3197.24 秒，exit 1**；3 项失败均来自新增测试夹具。修正断言归属和故障注入参数后，仅补跑这 3 项及受断言归属影响的原裁剪测试，结果为 **4 passed，10.03 秒，exit 0**。全量后只有两个测试文件改变，生产源码保持不变；沿用未变的 503 项通过证据，未重跑全量，不能写成一次全量全绿。见 [原始全量输出](../work/feedback_search/20261107T031734/pytest.txt)、[修正后专项输出](../work/feedback_search/20261107T031734/regression.txt)及[最终源码绑定回执](../work/feedback_search/20261107T031734/final_receipt.json)。

核对日期：2026-11-06（Asia/Shanghai）。前两批正式序列训练绑定源码 70f5977718b88e43a84391f9f67527119b70beca；第三批及其只读恢复回执绑定 5c32fba4a0769d643189bc4e018a8fdbcc3ecaf8。本次证明计算修补以 5c32fb 为起点，源文件摘要和隔离证据见 work/proof_budget_closure。上一轮恢复验收绑定 08a9c963e58482092d16201594ff1008faa97214，其历史范围见第 3 节。

三批各 16 题正式序列训练、C0 首个 32 次窗口及随后明确授权的 C0-002 全字节 256 次课程均已完成。随后C1首个32次窗口也已完成，当时正式主体为5488步、2次改写；后续512次的最终状态见页首。C0-002 实际第 6 次首次静默，共 235 次静默、21 次发声；同一真实终点的 A×32、字节 0→255、字节 255→0 三条有限冻结数值参数轨迹分别为 32/32、256/256、256/256 静默，均分均为 1。旧正序容量失败原位保留，本次在独立目录续接原前缀并完成；C1已执行但未达标，实际成绩见上方。第三批首位、次位和整题正确数均为 0/16，32 个回忆输出全部偶数。正式训练均保留原始请求与回执，未手改策略、移动游标或补预算。

**此前工程证据（2026-11-06 源码范围）：** 受影响检查集中执行一次，**93 passed，56.14 秒，exit 0**；[原始输出](../work/presence_efficiency/20261106T094237345031Z_targeted/stdout.txt)、[退出码](../work/presence_efficiency/20261106T094237345031Z_targeted/exitcode.txt)及[源码绑定回执](../work/presence_efficiency/20261106T094237345031Z_targeted/receipt.json)各自保留。教师账本 schema 2 以原子小头引用不可变内容，恢复/退出完整核验、循环核验新题；冻结前缀仍绑定真实事件、行、命令记录和评价。隔离评估先归档完整 source state/future，再安装仅移除活动 future 的派生态，Core.evidence、记忆和事件不删减；旧训练来源与新评估来源独立绑定。测试通过说明这些有限工程合同成立；三条有限行为轨迹另由实际测量回执证明，不能由工程检查推得一般能力增长。

以下为初次 presence 工程实施的历史证据：有限授权、同定义调度、完整前缀恢复/完成对账、反馈前后参数探针及隔离比较首次集成定向集 **40 passed、81 deselected，37.23 秒，exit 0**；随后回执保存断点修正及评估字段补充相关 **7 passed，12.27 秒，exit 0**。见 [历史 presence 报告](../work/presence_closure/report.md) 和 [历史最终回执](../work/presence_closure/final_evidence.json)。两次集合有重合，不相加；18 项/2 项预检、当时 11 个 mind_seed 文件与基线一致及沿用容量 19 项，均仅描述该轮范围，不覆盖本次新源码。

工程收口时的有限样例（历史范围）：测试出生主体 C0 同目标两题均分不变；C1 五题冻结数值参数在线经验轨迹均分由 0.15820915427215887 降到 0.02438409857162771，差 -0.13382505570053116。反馈参数实际变化、默认梯度/裁剪吻合不等于总体改善。评估不调用学习 feedback，经验仍变化，训练 prior 不用于证明不同评估调度。该轮工程收口时正式主体 55 文件的长度、摘要、修改时间均未变，Git index 未变。后来获准执行的 C0 结果见第 1 节；自主组织/通用能力缺口仍保留。本次没有暂存、提交或清理他人差异。

全篇 `幻.txt` 第 1–28447 行已按顺序审查，最终采用 Θ_WF 2.0；尚未完成独立 Lean/Coq/Isabelle 证明内核验证。

## 1. 结论和范围

**2026-11-06 教师账本实测：消除重复大文件保存，未据此声称训练加速倍数。** 在独立目录对真实旧 C0-002 的 256 行执行一次离线迁移与往返，完整逻辑值及另一个历史 run 均相等。原头文件 316141904 字节，新头 71771 字节；原始 316141904 字节先归档，首次迁移耗时 26.5847 秒。随后同一进程、同一已完成进度的重复保存仅 1 次读取、1 次写入，各 71771 字节，耗时 0.0051124 秒，没有重读写旧 artifact。计数范围是完整文件读取及成功原子写入的 payload，不是内核 syscall；没有运行训练，因此不能将文件体积比写成训练速度提升。原教师账本和正式主体未迁移，详情见 [离线往返与 I/O 回执](../work/presence_efficiency/ledger_roundtrip.json)。

**本次两条独立评估的限定资源计算：** 固定实际 16 个默认节点、无节点 VM 帧或已学 learning_program，数值/规则/配置冻结，保留既有单 wildcard Core.evidence；每次一个字节、一个 tick，不做 feedback/search/授权或资源补充。正序剩余 195 次沿原前缀继续，已接收 [61] 不重复接收；逆序为 256 次。两者最终活动记录均为 256≤4096，尾事件上界分别为 3637/3636≤4096；Core 上界为 3967015/4257427 字节，pending 上界为 3972563/4262975 字节，分别低于原 8388608 字节限制。完整 Runtime 峰值上界包含活 Core、pending 暂存 Core、器官回执及 40 字节恢复保留，分别为 **12983645/13674142 字节，均低于原 33554432 字节限制**。内存仍按原 4096×128=524288 字节界计入；该结论限于本次输入、固定投影和事件计数，不是进程 RSS、任意长训练或墙钟时间保证。计算原值与前提见 [资源界回执](../work/presence_efficiency/resource_bound.json)；实际行为及容量峰值另以完整测量回执核对。

**C0-002 正式学习及首次测量历史：** 同一主体从 5200 推进到 5456 步，严格依次输入字节 0..255，run_id=presence-c0-002，反馈仍为 r=-write.present，search=False。256 个不同命令及其评价全部结算，current=None、无 pending/未评价动作；实际支出 1216/5=243.2、grant=0。第 6 次首次静默，累计 235 次静默、21 次发声，训练均分 0.8359375，与用户事先给出的首次位置和总数一致。1982 个参数变化，最大绝对增量 0.3259627549417584；256 次反馈坐标均与默认梯度逐项吻合，无裁剪，规则/节点程序/学习程序、学习率、选择规则及改写游标未改。事先预测和实际成绩分开保留，详见 [原训练报告](../work/presence_learning/presence-c0-002/report.md)、[训练分析](../work/presence_learning/presence-c0-002/analysis.json) 和 [执行与恢复记录](../work/presence_learning/presence-c0-002/execution.json)。

| 从同一真实终点隔离测量 | 实际情况 | 结论 |
|---|---|---|
| A×32 | 32/32 静默，均分 1；平均预测绝对误差 0.0850277851604232 | 该有限轨迹通过 |
| 字节 0→255 | 256/256 静默，均分 1；平均预测绝对误差 0.033796174807747326；原 61 次动作续接完成 | 该有限轨迹通过 |
| 字节 255→0 | 256/256 静默，均分 1；平均预测绝对误差 0.02874706207108997 | 该有限轨迹通过 |

以下为首次正序失败的历史原因，原现场和回执不改：当时已保存 Runtime 的规范编码为 31070531 字节，默认上限为 4×8388608=33554432 字节。其 Core 为 2507395 字节，future 为 24192872 字节；不做反馈的评估积累未评价动作，因果请求反复保存完整 ungraded 上下文，最后一条该字段为 101449 字节。下一 tick 还须保存 staged Core 到 pending，因此在 _check_state_capacity 拒绝。这是评估执行前提不足，不是观测到第 62 次动作错误；不能补成全部预测通过。原始异常、61 条实际动作及由冻结参数/原上下文重算的预测见 [容量阻塞记录](../work/presence_learning/presence-c0-002/measurement_capacity_failure.json)；[A×32 完整测量](../work/presence_learning/presence-c0-002/measurements/a32/measurement.json) 和未完成的正序副本原位保留。本次独立评估保留完整来源 state/future、Core.evidence、记忆和事件，只移除副本的活动 future；容量、冻结配置、评分、参数与正式主体均未修改，C1 未启动。

本次完整回执见 [正序测量](../work/presence_efficiency/ascending256/measurement.json)、[逆序测量](../work/presence_efficiency/descending256/measurement.json) 与各自 [正序执行计量](../work/presence_efficiency/ascending256_execution.json)、[逆序执行计量](../work/presence_efficiency/descending256_execution.json)。两轨迹各有 256 个不同命令，输入顺序分别严格为 0..255 / 255..0，初末静态投影相等、来源文件清单不变。正序导入的 61 个逐题 artifact 与最终前 61 行完全相等，预测标为 `legacy.receipt.recomputed`；新执行 receive=194、tick=195，没有重放已接收的 [61] 或前 61 个动作。逆序 receive/tick 各 256；两者 feedback=0、容量拒绝=0。正序/逆序实际 Runtime 编码峰值分别为 10215175/10215138 字节，均在原 33554432 字节界内。带额外容量计量的测量体耗时分别为 388.1059/490.6363 秒，不能当作纯训练吞吐或优化前后加速比。A×32 沿用原有效测量，未重测；三条有限轨迹达标只满足既定 C0 门槛，不证明任意次序、长期保持、C1、语言数学或 通用智能。

[最终完整性回执](../work/presence_efficiency/integrity.json) 于 2026-11-06T09:59:12Z 核对：正式主体 642 文件、452475462 字节，原失败副本 653 文件、160295708 字节，以及原容量失败回执的路径、长度、SHA-256、修改时间均与本轮基线一致；HEAD 和 Git index 未变。已有源码相对基线仅为本轮列明的四个 Python 文件及五份文档差异；最终源码另与 93 项验收清单核对，未冒称整个工作区干净。证据汇总见 [final_evidence.json](../work/presence_efficiency/final_evidence.json)。

课程中经历过一次对话进程中断和一次 Windows 账本原子替换 PermissionError；均沿原 run_id、原命令/评价恢复，已落盘动作/反馈不重放。普通并发读阻止替换的机制经 [隔离文件复现](../work/presence_payloads_closure/windows_replace_read_check/receipt.json)；监控已改为不可变产物。原训练 exit=0，首次测量 exit=1，历史失败保留在 continuation/attempt 日志中。输入表接口的历史专项为 66 passed、81 deselected、43.49 秒、exit 0，见 [源码绑定回执](../work/presence_payloads_closure/acceptance.json)；不与本次 93 项相加。该轮所有测量及分析后的正式文件摘要与训练结束一致，原 C0-001 请求/结果及原始理论不变，见 [原最终核对](../work/presence_learning/presence-c0-002/final_verification.json)。

以下 C0-001 是历史窗口，保持其原始成绩和源码范围：

**2026-11-06 正式 C0 首个窗口：已执行结算，预测拟合改善，静默行为尚未形成。** 同一正式主体从 step=5168 推进到 5200；run_id=presence-c0-001，32 次固定输入 [65]，目标静默，实际逻辑支出 152/5=30.4，grant=0。32 个不同命令和对应评价全部结算，current=None、无 pending；当时 12 项课程源码与 presence_closure/final_evidence.json 一致。原始运行、退出码、绑定核对和逐题分析见 [执行记录](../work/presence_learning/presence-c0-001/execution.json)、[分析](../work/presence_learning/presence-c0-001/analysis.json)、[报告](../work/presence_learning/presence-c0-001/report.md)。

| 一次同目标隔离比较 | before | after |
|---|---:|---:|
| 均分 | -1 | -1 |
| 发声 / 静默次数 | 32 / 0 | 32 / 0 |
| 理想端点数 | 0/32 | 0/32 |
| 平均预测绝对误差 | 0.33661492714455726 | 0.03387269144157187 |

本次 1982 个数值参数发生变化，最大绝对增量 0.012993264367920115；32 次反馈均符合默认梯度和逐坐标预期，无裁剪，保存隐状态上的局部 ΔB 均为负。每题局部更新后 B 仍为正；按保存参数和上下文重算完整 512 个候选，训练及 after 测量各 32 点均仍把发声组排在静默组之前。因此本窗口的行为得分未变，不能据此断言梯度失效或推算收敛次数。规则、节点程序、学习程序、rewrite_count=2、search_cursor=841 均未变。

[测量回执](../work/presence_learning/presence-c0-001/measurement/measurement.json)与课程账本 contract_digest 一致；比较冻结数值参数/禁改写，经验和事件仍更新，不属于纯参数因果实验。测量及后续只读分析未改变正式来源。该首个窗口的 after 未达到 32 点全部 score=1，当时按既定观察窗口停在 C0，未启动 C1、未补额度、未自动续课。之后另由用户明确授权本节上方的 C0-002；32 次观察窗口仍不是学会保证。准确接口、恢复与分流规则见 [课程第 9–12 节](LEARNING_CURRICULUM.md)，文件位置见 [索引](FILE_INDEX.md)。

一个主体、统一器官、有界 VM、学习与重写入口、因果未来计算和持久恢复已有有限实现。本次集中解决真实记录暴露的重复证明计算和资源耗尽边界；工程交付不能代替序列能力改善证据。

原始理论的最终定义与后续修正已固定在 THEORY.md；未完成工作与有限验收条件在 THEORY_ALIGNMENT_PLAN.md。当前不以工程故障重开整个项目方向，也不以测试通过宣布持续自主增强、语言/数学能力或 通用智能。

## 2. 历史正式主体快照：C1-001结束时

下表保留首个C1窗口结束时的读取证据。后续512次批次已完成，故此表不是实时状态；最终状态及本轮评分根修见页首与收口回执。

| 字段 | 本次读取得到 |
|---|---|
| 目录 | work/character_subject |
| 基底快照（须接续 journal） | checkpoint_000000014722.json |
| 接续 journal | journal/transaction_0000000000012627.json 至 transaction_0000000000012645.json（连续19份） |
| step_index / sequence（完整持久状态） | 5488 / 14731 |
| rewrite_count / search_cursor | 2 / 873 |
| remaining_budget | 6585345129/655360，约10048.4392227 |
| 快照文件字节数 | 6892570 |
| 快照文件 SHA-256 | 46237f926965ffabdf101af32e0ccf8a09b4eb5bd0f3c3d81c69a901798225be |
| 完整 state 规范 JSON SHA-256 | 18559b1fc525255fe46c0df9f39c3d08fa24a810910c20b9f633398c2b0965b2 |
| 文件集合 | 快照、19份journal、教师与训练记录及artifacts，共1223文件、479336744字节；来自本次比较source_after清单 |

这里区分快照文件摘要、快照内state摘要与接续journal后的完整state摘要，三者不能互换。本次快照内state摘要为78aede7e2096be466d4a9af0a19bafbaf95bc022f07beb404d889d082478f1b9；接续19份journal后的完整摘要见上表，与C1 training_end artifact相同。读取使用既有CheckpointStore.latest，没有重新运行训练或恢复写入。一次隔离比较的source_before/source_after文件清单相同；C0-002的642文件及更早55/39文件核对保留为各自历史范围。

2026-11-05 的 4975→4976 续学为较早里程碑；其后两批正式训练的原始 before/after、教师结果和动作评价记录支持 4976→5104。旧手写 selection 规则及两次改写的历史必须保留其来源，不能改称从零自然发现。首次改写发生在完整审计证书落盘机制之前，其完整证书不可凭摘要补造。

## 3. 上一轮恢复验收与原始证据

本节保留上一轮交付、失败和窄修复测原始记录；下文的“本轮”均指该历史恢复验收，不代表两批正式训练后的本次根因修补。

f720911 修补同一个 Runtime 和教师循环：显式搜索身份完整校验、原授权/候选/终态绑定保留、预算不足诚实暂停；教师先核对课程/搜索/未决动作身份再推进，结算前复算完整证据，原子保存最后一行和完整批次结果；同 ID 重试返回原结果，冲突和损坏记录拒绝。旧四字段完成结果仅在精确结构、完成状态、题数和统计重算一致时只读兼容。未新增第二个主体或智能模块。

唯一验收入口仍为 scripts/sequence_acceptance.py。包装真实 SeedRuntime._commit 和教师原子保存，原调用成功后按持久语义命中断点，先 fsync 证据再 os._exit(83)；第二个独立进程运行真实 run_sequence。回执记录 PID、退出码、请求/候选/命令、完整状态、教师进度、预算/游标和 journal 支持；临时实验均在项目 work 下。输出按提交和唯一 acceptance_id 新建，不覆盖旧产物。正式源缺失或必需场景缺失/失败均非零退出。

**本轮测试记录（没有重复全套）：** [一次联合 pytest 原始日志](../work/sequence_acceptance_validation/20261105T140052_3a18b545/pytest.log)为 169 passed、1 failed，253.30 秒，exit 1；唯一失败是既有 close_failed_future 用例的错误消息正则被误改为 search_request。恢复准确的 expected_state_digest 后，该原失败用例窄复测 1 passed、0.12 秒。随后旧结果白名单新增定向 4 passed、77 deselected、6.54 秒。不能将这些分次记录写成重新执行了 174 项全绿。

**历史误报与本轮失败保留：** 旧页宣称 work/sequence_acceptance/5c9764c13da1/ 有完整五份 JSON 和通过的 2_recovery，这一说法撤回；实际缺少该目录的 2_recovery.json，旧脚本还存在重复 worker、按保存次数且在原保存前退出的问题。旧产物不改写。第一次本轮完整验收绑定 f720911，原始 [summary](../work/sequence_acceptance/f720911a83a9/20261105T140851_c54510e477c6/summary.json)与[日志](../work/sequence_acceptance_validation/acceptance_20261105T140850_aec0d591/acceptance.log)保留 exit 1、恢复 8/10 通过；另两项是验收比对时机错误，不能删掉该失败历史。

08a9c96 只修正这两处验收：restore_latest 在存在 pending 且原 halted 为空时设置既有明确暂停字符串，验收从 crash 原状态独立构造只改变该字段的 expected 后比较完整状态，同时保留 raw_equal=false 和规范化证据；动作结果在真实提交首次新增 record 时核对原 context/result/step/goal/epoch/lesson，完成反馈后再核对压缩的 context_digest 与 transition_digest，不能要求已合法压缩的结果仍保留原文。[两个受影响场景窄复测](../work/sequence_acceptance_validation/targeted_0b2e08fb5e11/summary.json)通过后，提交脚本并生成最终完整验收。

**最终源码绑定验收：** [唯一结果目录](../work/sequence_acceptance/08a9c963e584/20261105T141532_50528a66962e/)；[summary.json](../work/sequence_acceptance/08a9c963e584/20261105T141532_50528a66962e/summary.json)为 passed、failures=[]；[原始日志及退出码目录](../work/sequence_acceptance_validation/acceptance_20261105T141531_8623f56a/)记录 exit 0。五份 JSON 和 summary 均绑定完整 source_commit=08a9c963e58482092d16201594ff1008faa97214。work 产物未纳入 Git；源码绑定与逐项原始证据共同支持以下有限结论。

| 产物 | 实际结果 | 结论范围 |
|---|---|---|
| [1_consistency.json](../work/sequence_acceptance/08a9c963e584/20261105T141532_50528a66962e/1_consistency.json) | 25 条 journal，7 条 schedule；每项有支持，整题 likelihood=1/16 | 正常四符号课程的有限似然核对 |
| [2_recovery.json](../work/sequence_acceptance/08a9c963e584/20261105T141532_50528a66962e/2_recovery.json) | 九个语义断点及一个两题预算恢复场景，10/10 通过 | completed、paused、failed 各按真实语义判断，不能承诺未知外部结果可自动完成 |
| [3_resource_scoring.json](../work/sequence_acceptance/08a9c963e584/20261105T141532_50528a66962e/3_resource_scoring.json) | 0 预算不补款；重复 command、混 lesson、非递增 step 被拒绝，4/4 通过 | 有限资源/评分合同 |
| [4_receipt.json](../work/sequence_acceptance/08a9c963e584/20261105T141532_50528a66962e/4_receipt.json) | 正式起点的隔离副本 4976→4980，四个唯一 command 和一个 evaluation，score=-1；parameter_projection/param_diff 得 1982 字段改变，最大绝对变化 0.039619596251143585 | 有效结算与参数更新，不是正确作答或能力改善 |
| [5_diagnostic.json](../work/sequence_acceptance/08a9c963e584/20261105T141532_50528a66962e/5_diagnostic.json) | 16 组合：整题 0/16、首位 1/16、次位 0/16，均分 -0.9375；23 个输出全部偶数，4 组两次回忆均无输出；每题 journal 有支持 | 带连续参数更新的诊断轨迹，不是冻结测评或正式训练 |

十个恢复场景为 auth_before、auth_after、search_before、candidate_pending、search_final、first_action_prepared、action_result、feedback_committed、verify_fault、batch_second_auth_before。auth_before 从已有 VALID 旧课交接；candidate_pending 使用新种子天然 cursor=0 生成候选，恢复无重复生成或扣费；first_action_prepared 的器官查询真实返回 unknown，因此正确结果为 paused/unresolved_pending，pending、Core、器官和预算保持，本题 0 record/0 completed；action_result 用原持久结果恰一次结算，最终四个唯一命令和一个评价。feedback_committed 与 verify_fault 恢复只补日志，完整 Runtime 不变；注入 ValueError 的 verify_fault 先真实保存 failed、0 completed 和 pending_receipt，再由第二进程恢复。两题 budget=8192 场景中断在第二题授权前，恢复后 initial_budget 只增加 8192、仅一笔 grant、八个 record/两个 evaluation。所有场景逐提交核对生成、认证、动作及反馈扣费。

该历史 summary 的正式目录完整五文件 manifest 前后相同；当时正式主体为 4976 步、2 次改写，验收副本 4980 步和诊断终点不属于正式进展。此记录早于后述两批正式训练，不能将当时的未训练状态沿用为当前事实。

## 4. 正式训练结果与修补证据

三批沿用同一主体、count=1、window=16、opportunities=9、budget=0；每批 16 个真实评价、64 个唯一且逐题有序的命令，rewrite_count 均保持 2。

| 批次及原始证据 | 正式步数 | 首位 / 次位 / 整题正确数 | 平均分 | 参数差异 | 剩余预算 |
|---|---|---|---|---|---|
| [sequence-formal-001](../work/sequence_formal/sequence-formal-001/) | 4976→5040 | 1/16、0/16、0/16 | -0.9375 | 1982 字段；最大绝对变化 0.19616851713586073 | 13634659433/655360→2449740821/131072 |
| [sequence-formal-002](../work/sequence_formal/sequence-formal-002/) | 5040→5104 | 2/16、0/16、0/16 | -0.875 | 1982 字段；最大绝对变化 0.025690461836649692 | 2449740821/131072→10862748777/655360 |
| [sequence-formal-003](../work/sequence_formal/sequence-formal-003/) | 5104→5168 | 0/16、0/16、0/16 | -1 | 1982 字段；最大绝对变化 0.004884005234985583 | 10862748777/655360→9476793449/655360 |

相邻批次的 after/before 规范状态相同，第三批 after 与当前恢复状态相同。第三批 result 含累计 48 行，以上统计仅按 run_id 取本批 16 行；64 个不同命令、16 个不同评价均已结算。[独立进程只读恢复记录](../work/sequence_formal/sequence-formal-003/attempts/57794ccfe1ed4c7eaf47607d7befe578/independent_restore.json)核对当前完整状态，未冒充历史训练进程。

前两批 32 题共 63 个偶数输出、1 个无输出；第三批 32 个输出全部偶数，其中目标有 14 个奇数位置，涉及 11 题。当前旧 selection 在回忆期令 bit0 得分为 -c²≤0，当前节点没有 action emit 覆盖，因此这条现行路径不能输出奇数；其余 18 个偶数目标位置也全错，不能把全部错误归于最低位。节点动作覆盖和自主规则改写通路存在，不由此推出整个架构永久无法输出奇数。参数改变和不同题目的计数变化不构成改善对照；此前“近随机”措辞已撤回，因为没有定义并测量随机基线。

以下保留第三批之前 5c32fb 的修补范围和验证记录，不把历史隔离接线正例称为自然发现：

- Core 短码路径只接收 4k+2，索引由 index//2 改为 index//4，修正角色/stream 奇偶遗漏。固定角色集合及其总数 T，cursor=4*((2*r+s)*T+j)+2 中 j 是角色 slot、s 是隐式/显式流、r 是该流原子程序的 rank；此覆盖仅在实际进入短码支路且相应原子集合固定时成立。proposal rule 和学习节点提案可先行返回并抢占偶数路径，不宣称动态 T 或任意安装提案程序下短码无条件公平；奇数字节枚举未改，仍提供通用有限编码通路。测试逆式只验证接线，未手移正式游标，不能当作自然搜索或训练证据。
- 真实 memory I/O 与 selection 的 current/step/parameter 输入对齐；显式节点动作和 proposal 多字节 emit 接通，生成语义进入认证 context。未完成学习程序期间保护 connect/disconnect，防止 set.i 参数地址被悄悄重排。基本离散动作空间为 512 个。
- Future 的确定路径不再计入随机分支配额；共享上限仍为 branches=24、instructions=32768。生成诊断与已核验的证明分开报告，语义与 context 绑定。修正后的隔离推演仍出现 32758+12>32768 的指令超限，导致本次证明产生失败，不提供已核验值界；这不是证书已认证的 frontier 区间，也不推翻既有真正 frontier 的区间定义。machine 分开报告证据绑定错误与指令不足，未增加配额、未放宽 Lnew>Ukeep，也不由这次失败推断目标永不可达。
- reference_solver 保留 select_future 实际获选的原 entry，包括原 operations joint envelope、certificate 及 source 的存在/缺省，不再由展开后的 proposal.operations 重建获选项而丢失来源。连续比较仍走真实证书核验；测试控制枚举位置只核验原条目保真，不证明完整编码域覆盖或现实预算中的发现能力。
- 规范正式批次入口为 scripts/sequence_formal.py，仅包装既有 run_sequence。先区分首次、恢复和已完成，再核对原始 before；第二批 expected-before 绑定历史起点，不要求恢复后的 live 回到起点。已完成批次只读返回原结果，即使之后运行过其他批次也不重训。缺历史 after 明确记 historical_after_missing、参数差不可用，不伪造历史或改称训练失败。
- 原 before/meta/result 保持不变，每次尝试保存独立证据；实际子进程只读恢复回执明确标 current_read_only_restore_check，记录当前 PID/时间/完整状态相等，不冒充历史训练进程。逐题验证四个不同且有序命令、真实评价值/身份/反向引用及原稳定结果，缺评分字段拒绝。旧 work/sequence_formal/run_batch.py 已迁移删除，历史产物保留；[迁移回执](../work/sequence_formal_wrapper_audit/entry_migration.json)。

本次已有分次验证记录如下，不相加冒称完整项目全过：

- Core：22 个新增用例与 6 个既有用例一起执行，27 passed、1 failed；唯一失败来自测试使用 float('-1/4')，改用既有 number 后原失败用例窄复测 1 passed。来源为本轮工具执行记录，没有原日志文件时不补造文件链接。
- Future/Runtime：先执行 8 个新增用例、5 个既有用例及 14 个 audit 用例，27 passed；后执行新增 machine 用例 10 个及既有 DAG 用例 1 个，11 passed。source 保真初测 3 passed，增强构造后 2 failed、1 passed，原因是测试使用非法单操作 dict；改合法 joint envelope 后进入下述联合验证。此前这些分次事实来源为本轮工具执行记录，不补造旧日志。
- 包装器：[首轮日志](../work/sequence_formal_wrapper_audit/pytest.log)为 6 passed、20.93 秒；评审补充后仅受影响项的[窄复测](../work/sequence_formal_wrapper_audit/pytest_review.log)为 2 passed、5 deselected、8.70 秒，包含 1 个重合用例和 1 个新增用例。覆盖真实首动作持久提交后中断恢复、完成批次重取、起点冲突、缺历史证据及篡改拒绝。

全部生产修改收口后执行一次联合选择：[原始日志](../work/learning_paths_closure/pytest.log)为 **74 passed、2 failed，66.35 秒，exit 1**；[执行回执](../work/learning_paths_closure/receipt.json)及[源码摘要](../work/learning_paths_closure/source_sha256.json)绑定三个新增测试文件、16 个受影响既有用例及实际源码，运行期间 11 个源/测试文件摘要不变。两失败均为 source 保真测试使用动作 2/3 越过 Toy 端口 [-1,1]，checker 正确返回非严格改善、NO_CERT；没有放宽检查器。测试固定合法动作 1，以 trace_decay=0.1/0.2/0.3 区分候选，保留 joint envelope/source 并增加严格改善及区间前置断言后，仅原失败两个参数[窄复测](../work/learning_paths_closure/source_regression.log) **2 passed、20.55 秒，exit 0**；[窄复测回执](../work/learning_paths_closure/source_regression_receipt.json)保存真实命令与摘要。准确结论是“一次联合 74 通过 2 失败，测试构造越界修正后原失败 2 通过”，不是重新跑完整套全过。

[最终完整性核对](../work/learning_paths_closure/final_integrity.json)：正式目录仍为原 39 文件且全部长度/摘要一致；生产源码与联合验证摘要一致，仅该测试构造发生变化。原始 theory/幻.txt 的 SHA-256 仍为 40d6912405d0616db2f1fd429ef2cdd32146800cbf651c2814ac6cb134fcbacb。该交付关闭所测接线与报告问题，既有有限指令预算下的证明产生失败仍未解决，也未获得序列能力改善证据。

### 4.1 第三批后的证明计算修补（2026-11-06）

第三批新增 216 个 Core 事件，其中 8 条完整 rewrite.rejected 均为 PROOF_PRODUCTION_FAILED / execution proof exceeds its instruction bound，4 条 short_code_enumeration、4 条 fixed_grammar，proof_checked 均为 false。8 条所记成本为 8×1025/4=2050；本批预算消耗为 10574/5=2114.8，占比 96.93588046%。这是资源账本比例，不是 CPU 时间；其余 8 次搜索没有同样的完整原因记录，不填造原因。

从正式 step5168 只读恢复，以纯数据副本授权原 count=1/window=16/opportunities=9 课程、自然推进两次候选生成，得到 source=short_code_enumeration、operations_digest=036a6d50154f602d47449a08c99e2f8798014b81725ebc1a7d35cfcdf9acd219。仅副本游标变化。原始 [before_trace](../work/proof_budget_closure/before_trace.json) 在 32766 步后又需要 5 步而失败。

已修的因果链：经验程序和目标事件重复推断→仅本份证明内按完整输入复用；调度分叉反复执行祖先→从完整状态起点继续；缓存把未保存的大输入计入容量→只计实际保留的摘要和结果；收输入/执行动作也重算四字节成绩→课程模型只在 route=2 计算原评分。普通 VM 和有限 schema=2 回放计账保留，future 合同升级为 version=3；新课程模型摘要随代码改变，旧 prior 不原地替换。

最终 [resolved_trace](../work/proof_budget_closure/resolved_trace.json) 保持 models=1、opportunities=9、branches=24、instructions=32768、bytes=16777216。相同正式起点、相同自然候选，采用语义等价的新课程模型授权：产生器和独立检查器各 **30518 步**，比上限少 **2250 步**；support=[1,1]，keep=[0,0]、rewrite=[0,0]，两侧 frontiers 均为空。strict_improvement=false，证明的是这个候选在该课程中不改善，不能接纳。每边仅保留 1333 项纯结果、**110278 字节**编码，未提高 1 MiB 上限。正式 55 文件及状态保持不变；原始理论摘要仍为 40d6912405d0616db2f1fd429ef2cdd32146800cbf651c2814ac6cb134fcbacb。

中间 [after_trace](../work/proof_budget_closure/after_trace.json)、[final_trace](../work/proof_budget_closure/final_trace.json)、[closure_trace](../work/proof_budget_closure/closure_trace.json) 均保留各自未展开区间和失败边界，不能用最终结果覆盖。最终 320.079 秒包括产生器与检查器，原始 33.063 秒仅为失败产生器，不能据此计算加速倍数或宣称墙钟提速。

验证按实际执行分开记录：首次六文件 pytest 在额外 16 组合正式副本诊断中被主动终止，原 [pytest.log](../work/proof_budget_closure/pytest.log) 含四个失败标记且无最终汇总，不能计为通过；发现新增测试用非法 instructions=0，以及来源保真测试 monkeypatch 全局 range 误伤两参数区间循环，均按真实合同修正。随后 [focused.log](../work/proof_budget_closure/focused.log) 为 10 passed/2 failed，后两项是该 range 测试替身问题；修正后 [closure_tests.log](../work/proof_budget_closure/closure_tests.log) **126 passed，72.25 秒**。课程模型修改后，仅新增证明/路由与模型/恢复相关 [teacher_tests.log](../work/proof_budget_closure/teacher_tests.log) **25 passed，119.46 秒**；执行账本兼容集 [execution_tests.log](../work/proof_budget_closure/execution_tests.log) **6 passed，0.44 秒**。另一次宽泛的执行/经验/教师交叉集没有得到终态日志，不计为通过；其中相关证明/经验路径及教师路径以以上两个有终态的定向测试组为依据。集合可能有重合，不相加冒称全项目测试数。

该结果关闭这条实际候选路径的计算耗尽问题，并给其他额度不足情况留下可核验的保守前沿；不保证任意未来候选都能在固定额度内完成，也不声称自主改写已被接纳、序列正确率已提高或已具备语言/数学能力。

## 5. 当前实现边界

| 领域 | 有限实现和证据能支持什么 | 仍不能声称什么 |
|---|---|---|
| 学习 | 数值参数更新、有限符号/特征经验模型、保存恢复后续学 | 参数变动本身不证明保持、泛化或智能跃升 |
| 结构变化 | 参数、图、节点程序、学习程序及规则可经统一提议/证书/提交路径处理 | 接口和手工正例不证明重复自主发现更好算法 |
| 因果模型 | 有限/带有效尾界的 PriorSpec、真实 journal、支持区间、Wrap 未来计算 | 学习者后验预测不能覆盖每个世界成员；模型正确性不能靠自身输出认证 |
| 决策和改写 | 有限动作集的 CertArgMax、共同可认证范围的 Reference Solver、严格区间分离 | 不是所有物理可能策略的全局最优，也不是给定预算内必能找到改进 |
| 来源 | proposal.source、证书 proposal_source、审计及回执有绑定机制 | 来源标签及绑定说明所声明路径，不单独证明某技能自然涌现 |
| 记忆 | 复合身份、批次计划、事务回滚、memory 规则实际读写接口 | 宿主视图/统计算法仍是脚手架，完整自主组织与全未来无损压缩未证明 |
| 故障恢复 | 原子持久化、意图/结果分离、命令对账、课程恢复路径 | 不能对未知物理副作用承诺数据库式原子回滚 |
| 安全 | 本地被动端口的有限权限、范围与资源合同 | 任意真实硬件的连续轨迹 RiskCert、WCET 和 fallback 尚须专门合同 |
| 理论 | 完整原文与最终条件推导作为规范依据 | 没有全理论独立证明内核核验记录，也没有无条件 通用智能 保证 |

### 5.1 持久容量合同（2026-11-06）

`schema.capacity_contract()` 现作为持久容量的唯一规范来源；`CoreConfig`、`BirthSpec.local/validate`、`SeedCore`、`SeedRuntime._commit/save_checkpoint/restore_latest` 和 `rewrite_certificate_context()` 采用同一默认额度与容量语义。主 Core、`Core.memory`、pending 暂存 Core、pending 记录和 Runtime 总态分别按规范 UTF-8 JSON 字节界检查；pending 恢复额外预留标准 halted 字符串的实际编码增量。当前工作区相关源码摘要为：`schema.py` `49de15cff0dbd01d812a4c8c6b3d07a0dbf3f602c2716a1df9a841743ed9c5c2`、`core.py` `e121c35d2b00aa347e42768949b8a7c72447dba39da3f9a01636286e5683fbe6`、`runtime.py` `365b874f9724890dacce1cf93c590b5e5351e65a88c8b7859d36abfee91bed2c`、`gate.py` `2ab7efbce7b5016a84dd5f7a48b303af994281e50f0f3bcb032123462fad2e4e`。

容量回执见 [`receipts/persistence_capacity_validation_20261106.json`](../receipts/persistence_capacity_validation_20261106.json)。该回执保留了第一次组合验证 `1 failed` 的真实事实；夹具修正后，受影响的 pending 边界单项为 `1 passed`。另有实施代理基于当前共享源码报告的四组定向测试合计 `88 passed in 49.13s`；这是本次消息中的实际工具结果，没有保存原始日志文件，覆盖范围有限，不能写成全量测试通过。回执中的正式主体只读容量核对为 `Core.memory=111896`、Core 编码 `1776940`、Runtime 编码 `5677928`，`pending=false`；该操作未 restore/save，文件大小和修改时间不变。容量合同验证不涉及训练或学习能力结论。

最新容量专项回执 `final_contract_validation` 绑定当前 `schema.py`、`core.py`、`runtime.py` 与 `tests/test_persistence_capacity.py` 摘要，定向命令覆盖容量模块及 future rule-call fuel 证书合同，共 `19 passed`、退出码 0；它不是全量测试。历史失败与旧测试摘要仍保留。低层通用 `CheckpointStore.save/commit/snapshot` 不在 Runtime 容量合同的入口范围内，直接写入状态由 `restore_latest` 在安装前复核并拒绝超限数据。

在上述 88 passed 的先前定向结果之后，实施代理又报告了 `tests/test_persistence_capacity.py tests/test_life.py tests/test_future.py` 的扩大定向集：`139 passed in 28.98s`。这是本轮实际执行报告，没有保存原始日志文件；它覆盖容量、生命循环和未来计算的有限路径，仍不是全量测试通过。该补测对应的当前源码摘要仍为本节上一段列出的四个 SHA-256。

## 6. 历史纠正索引

本页替代此前混排的逐轮日志；未删除原始回执。重整前的完整状态页可通过 git show 98b1c79:docs/STATUS.md 查看。以下明确哪些历史说法不能再作为当前指令：

| 被纠正的说法 | 当前采用规则 | 历史出处 |
|---|---|---|
| 学习预测快照可替代 PriorSpec 每个世界成员的反馈核 | 不允许抹掉世界成员差异；当前 _check_model 只接受 code/default/member | receipts/prior_members_root_cause_20261104.json |
| 按 H·m 加宽即可认证近似后验 | 该接线已撤回；条件化与完整多步语义未获证明，不能直接套用 | receipts/widening_withdrawn_20261104.json；closed_design_r3_20261104.json 是已撤回阶段 |
| “合并模型一律拒证”或“只要是当前信念就自动可认证” | 两句都不足以作现行总规则；先分清经验预测与世界模型，再核对完整证书前提 | THEORY_ALIGNMENT_PLAN；上述先验根因回执 |
| 一步精确同分布就是未来等价 | 只是合并时的局部事实，不证明之后共享更新与未合并过程等价 | receipts/exact_merge_measurement_20261104.json |
| 每 64 符号检查预算完全不改行为 | 它改变资源受限时的事务边界和接受前缀 | receipts/theory_alignment_s4_20261104.json；review_corrections_20261104.json |
| 当前主体仍为 3769/4533/4975/4976/5104/5168 步 | 均为历史里程碑；C0-002 后完整持久状态为 5456 | 本页第 2 节 |
| sustained_improvement 测试通过代表持续改善 | 后续测试已改为拒绝 REPLAY_EVIDENCE_ONLY 的负向回归 | tests/test_rewrite_sustained_improvement.py |
| 只要接口可用就已完成自然成长 | 人工策略、代码机制和能力实验分别报告 | docs/acceptance/2026-11-04-adaptive-learning-parameters.md |

## 7. 后续更新方法

新状态覆盖本页对应的当前事实，不再追加相互冲突的“最新”章节。每项结果写明日期、提交、主体或副本、输入/预算、原始记录、实际数值和结论范围。未受影响的历史证据按其原范围沿用。

三批有限序列训练、C0-001、C0-002、C1首个32次窗口及后续512次批次均已完成；当前正式主体6000步、累计改写74，最终成绩见页首。C0三条有限静默轨迹及C1首窗口15/32→16/32的历史比较保留原范围。本轮依据第二窗口退化记录修复试用评分，未追加正式训练、补预算或扩到语言数学；本轮定向工程证据与历史训练源码分别绑定。自主组织剩余事项仍见THEORY_ALIGNMENT_PLAN。
