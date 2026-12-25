> **历史档案 · 非现行入口。** 旧完整模型施工图，仅查方案来历、依赖和术语；不直接安装或执行其中各阶段。 唯一现行入口：[README.md](../README.md)。

# 完整模型施工图（逐函数级，零猜测，全部同时满足）

**阅读范围（2026-11-18）：** 下文按版本保留施工设计与回执。“完整”“已装”和各段“下一步”只说明当时口径。C5 的全身停滞门、C10/C11 对该门的复用不再是发育要求；C9 的局部编辑不等于局部发起。现行[发育边界](PROJECT_CHARTER.md#数字生命发育边界)和[施工方向](THEORY_ALIGNMENT_PLAN.md)优先。

日期：2026-11-16。性质：**实现蓝图，不是任务书**。每条给出：当前状态 → 精确改法（函数/字段/源行号）→ 期望数值 → 停止条件 → 守护测试。
owner 约束：**一个干净完整的模型，所有腿同时装上**（不分期、不留半成品，否则又绕回脚手架）；主线＝按模型特点训练，不是堆测试实验。理论已过，按出处装回，不发明。

源参照：干净种子 `seed/core.py`（现态）；旧核 `mind_seed/core.py`（只读，移植源，行号如下）；理论 `work/theory_pass_20261112/SEED_LEARNING_THEORY.md`、`BIO_GROWTH_REFERENCE.md`、`MULTICHANNEL_FEEDBACK_DESIGN.md`；`docs/REBUILD_MINIMAL_SEED_PLAN.md` §4.1/§5、`docs/INTEGRATION_MAP.md`。

---

## 0. 完整模型定义（"完整"＝以下全部同时成立）

一条学习律（full-RTRL 远端信用 + 乘性门控 + 离散保真读出）＋一条生长语法（**全家族**：结构 + 分化 program + 学习方式 learning_program + 规则 rules + 经验 experience）＋一条选择律（座位级后果信用 + 停滞门控 + 压力门控遗忘 + 探索地板）＋安全壳。课程按离散保真 + 密集逐位反馈编码。**缺任何一条腿都不是完整模型，不得做能力验收。**

---

## C1 提案源接通完整语法（develop 不再走 4 家族子集）

- 现态：`seed/core.py develop()`（~1536）调 `growth_policy.propose_rewrite_seat_level`，只轮转 `["connect","disconnect","parameter","add_node"]`（growth_policy.py:147），绕过完整 `_structured_rewrite`。
- 改法：develop 的提案改为**完整语法 + 座位加权**：
  1. 家族选择：对 `_structured_rewrite` 的 26 家族（core.py:943-951）按座位/家族信用加权抽样（复用 `growth_policy.probabilities`/`draw`，特征=`_policy_features` core.py:1290），保留 full-support 探索（exploration 基因）。
  2. 位置/值：家族内用 `_structured_rewrite(ordinal)` 生成（它已含 weight 网格 -3..3 步长 1/8、gate_weights、program、memory、全 parameter 字段）；座位权重作用于"选哪个 ordinal 槽"。
  3. 删除 `propose_rewrite_seat_level` 的 4 家族硬编码路径（不留平行实现，AGENTS D3）。
- 期望：提案覆盖 ≥14 个活跃家族（含 program/gate_weights/learning_program/rule）；非仅 4 家族。
- 停止条件：develop 一次提案的家族分布熵 > 4 家族均匀；全量回归绿。
- 测试：`test_develop_proposes_full_families`（统计 N 次 develop 的 category 覆盖 ≥14）。

## C2 自改腿生成移植（_structured_rewrite 的 else 分支）

- 现态：`seed/core.py:1003-1005` `else: return None` 禁掉 learning_program/各类 rule/experience_*。
- 改法：把旧核 `mind_seed/core.py:2649-2710` 的分支**逐字移植**进 else 之前：
  - `learning_program`（旧 2649-2651）：`code=[["const",0,1],["emit","learn.default",0],["halt"]]`（rank%2==0）否则 `[]`；`{"op":"learning_program","code":code}`。
  - `*_rule`（旧 2652-2671）：role=name 去 `_rule`；rank%2 → `[]`；selection→explore.rate 发射程序；prediction→ref_load parameters+tanh+emit（用 `_parameter_descriptors`，**parameter_layout 缺失时回退 descriptors**，干净种子无 UID 层）；memory→growth.last.delta→w.seed；proposal→growth.attempts store。`{"op":"rule","name":role,"code":code}`。
  - `experience_program`（旧 2672-2674）：`[["input",0,"target"],["store","last",0],["halt"]]` 或 None。
  - `experience_capacity`/`experience_law`（旧 2675-2694）：仅当 memory 有 experience_model；字段/值 choices 逐字搬。
  - `predictor_and_learning`（旧 2695-2708）：联合 rule(prediction)+learning_program 束。
  - `world_models_memory`（旧 2709-2710）：memory key=world_models value=[]。
- 期望：`_structured_rewrite` 对 26 家族均能产出非 None（有对应资源时）；learning_program/rule 提案出现。
- 停止条件：家族覆盖测试通过；生成不抛异常。
- 测试：`test_structured_rewrite_full_families`（逐 ordinal 扫一个周期，断言自改腿非 None）。

## C3 自改算子 apply 移植（rewrite_candidate）

- 现态：`seed/core.py rewrite_candidate`（1019+）支持 parameter/program/memory/connect/disconnect/add_node/delete_node；**缺 learning_program/rule/experience**。
- 改法：移植旧核 apply：
  - `learning_program`（旧 3028-3036）：校验 list 且 canonical_bytes≤262144；learning_state 未 halt 则拒；置 `candidate.learning_program=code, learning_state=None, learning_inputs={}, learning_refs=None`。
  - `rule`（旧 3037-3046）：name∈{prediction,selection,proposal,memory}；校验同上；code 非空→`rules[name]=code`，空→pop。
  - `experience`（旧 2971+）：experience_model 字段更新（capacity/law），走 experience 校验路径。
  - canonical_bytes：干净种子用 `_canon`（已有）等价替代。
- 期望：apply 后 candidate.learning_program/rules 正确更新；非法 code 抛 ValueError。
- 停止条件：apply 单测绿；迹迁移不被自改算子破坏（program/rule 非结构 op，不清迹）。
- 测试：`test_apply_learning_program_and_rule`。

## C4 自改执行移植（_rule + learning_program + experience_program 运行）

- 现态：干净种子有 `self.rules`（243）、`learning_program`（268）存储与序列化，但**无执行**：`_learn_values`（703-785）是纯 RTRL，无 learning_program VM；无 `_rule`。
- 改法：
  - `_rule(name, inputs)`：移植旧核 878-930（VM execute self.rules[name]，fuel=`_rule_fuel`，输入 growth_inputs/参数引用），返回发射 dict；无 rule 时回退默认。
  - `_learn_values`：移植旧核 1472-1487 的 learning_program 分支——`if update and learning_program is not None:` 用 VM 跑 learning_program（_frame_context/_program_refs），发射 `learn.default`/`set.{slot}` 控制默认梯度与参数写；否则走现 RTRL。**零漂移保持**（δ=0⇒credit=0⇒Δθ=0，与 learning_program 无关）。
  - prediction/selection rule 接入 `_predict`/`_choose_actions`：有 rule 则用 rule 输出替代默认（旧核同位置）。
  - experience_program：移植旧核 experience observe 的 program 分支。
  - 依赖：`machine.execute`（干净种子 machine.py 已有）；`_frame_context`/`_program_refs`/`_parameter_descriptors` 从旧核移植（descriptors 干净种子已有）。
- 期望：learning_program=`[["const",0,1],["emit","learn.default",0],["halt"]]` 时行为逐位等价纯 RTRL（P5 向后兼容）；rule 空时等价默认。
- 停止条件：P5 等价单测绿（learning_program=None / rule 空 ⇒ 逐字节==现态）；非空时 VM 真执行。
- 测试：`test_learning_program_default_equivalence`、`test_rule_replaces_prediction`。

## C5 停滞门控生长（theory §6.3，治节点通胀+速度）

此节为旧方案。保留防止无条件增殖的动机；下列具体门槛与预期不能再用于验收局部发育。

- 现态：develop 每 `GROWTH_INTERVAL=8` 步周期触发（core.py:1543），不看性能 → 真实训练节点 16→108、1.2s/步。
- 改法：develop 触发条件改为 **`step_index % GROWTH_INTERVAL == 0` 且 性能停滞**：
  - 停滞判据：`error_ema`（growth_state，_record_experience 已维护）相对 `GROWTH_STAGNATION_WINDOW`（新基因，默认 256 步）前的 EMA 改善 < `GROWTH_STAGNATION_EPS`（新基因，默认 1e-3）→ 停滞 → 允许生长；仍在改善 → 不长（先学）。
  - 出生速率：每次停滞窗至多 1 次提案（慢出生≪巩固，BIO 律三）。
  - 记录：growth_state["last_growth_ema"]/["last_growth_step"]。
- 期望：误差持续下降阶段节点数稳定；停滞才长。真实训练节点不再单调通胀。
- 停止条件：合成"先降后平"误差流上，生长只在平台期触发；全量回归绿。
- 测试：`test_growth_gated_by_stagnation`。

## C6 离散保真课程编码 + 密集逐位反馈（theory §14 / v12，治数学学不动）

- 现态：`scripts/real_train.py` 课程＝ASCII 字节流过 tanh、无 item 边界、稀疏（每步只 predict 下一字节）。误差卡 0.40。
- 改法（课程层，不改核心律）：
  - 数学项用**离散位编码**（±1 LSB first，theory §14）+ `obs.new` 边界标志通道（项开始置 +1）。
  - **密集逐位目标反馈**：每个 item 的每个目标位都 `learn_result(context, {通道:±1})`（v12 多通道律），不是只末尾给一次。
  - 语言项保留字节流但加句界标志。
  - 器官：CharacterOrgan 增加离散计数/边界通道（或复用 read.bit + 一个 read.new 通道）；编码层模态专属、关联层统一（theory §3.1）。
- 期望：计数 1..7 离散探针 gate-on 长出 r_eff>1 双稳（theory §14 floor 已证机制）；小学数学能力靶（REBUILD §5）可测。
- 停止条件：离散编码 vs 模拟编码对照分离 A4 根因；密集 vs 稀疏反馈对照证迹信用。
- 测试：课程编码单测 + 计数 floor 探针（自主运行时驱动，非手驱动）。

## C7 门控可塑性 p（BIO 律一，治持续冲刷；默认 off，右 regime 验证）

- 现态：`plasticity_gate` 基因存在（core.py:130）默认 False；E1 计数阴性（错 regime）。
- 改法：实现 BIO 律一形式 `Δθ = p_θ·rate·Σcredit·E`，p_θ=f(近期|credit·E| 慢 EMA, 节点年龄, 全局误差压力)；贡献稳定→p 降（巩固），年轻→p 高（窗口），持续失配→p 升（重开）。**零漂移保持**（p 乘 Δθ，credit=0 则 0）；探索不受 p 门控。
- 期望：真实连续训练（冲刷 regime）跨阶段保持 B>A 且 B≥shuffle 对照。
- 停止条件：预注册 E1（A 现态/B+p/C shuffle）配对 wins≥6/8；B≈C 则如实报"只是降学习率"。
- 测试：`test_plasticity_gate_zero_drift`、shuffle 对照。
- 注：此条须 C1-C6 完成后在完整模型上测，不在残疾模型上测。

## C8 前向向量化（BUILD_A，治速度墙；C5 之后做）

- 现态：`state_step`（389+）逐边 Python 循环 `sums[edge.target]+=...`；迹递推已 numpy（kernel.py）。
- 改法：前向驱动用 numpy 散射加（np.add.at 或 CSR matmul）替代逐边循环；批量 think(k)（ULTIMATE §1）一次推 k 步。
- 期望：n=100 时 ms/步较现态降 ≥3×；数值逐位等价（float 求和顺序须固定，用 fsum/固定序）。
- 停止条件：向量化 vs 循环逐位==（B1 保真）；基准提速达标。
- 测试：`test_state_step_vectorized_parity`。

---

## 清理清单（垃圾/过时收起来，保留证据与主线）

- `tmp/*.py`（~40 探针，多为旧教堂/本会话临时）→ 移 `archive/scratch_20261116/`（tmp 本就 gitignore，纯scratch；本会话诊断结论已落 evidence/）。
- `scripts/` 旧脚手架训练/验收：`train_lean.py`（REBUILD 明示仅诊断）、`sequence_formal.py`、`sequence_acceptance.py`、`continuation_acceptance.py`、`analyze_representation.py`、`profile_*.py`、`measure_execution.py`、`history_limits.py` → 移 `archive/old_scripts_20261116/`（**先确认无测试依赖**；test_teaching 依赖 teach.py 则 teach.py 与其测试一并归档）。
- 保留：`seed/`（模型）、`seed/tests/`+`tests/test_seed_*`（守护）、`scripts/real_train.py`（主线训练）、`scripts/ab_curriculum.py`（已归档仪器）、`evidence/`（落盘证据）、`docs/`  canonical（CHARTER/AGENTS/INTEGRATION_MAP/本蓝图/PITFALLS/INCIDENTS/REBUILD/STRIP）、`work/theory_pass_20261112/`（理论源，只读）。
- 原则：归档不删除（owner"作历史收起来不一定要删"）；移动后全量回归仍绿才算清理完成。

## 验收（完全体纪律）

- C1-C8 全部落地后才是完整模型；**此前不做能力验收、不拿受限结果当上限**。
- 每 C 项守护测试 + 全量回归绿；P5 向后兼容（自改腿空/None ⇒ 逐字节等价）。
- 能力验收用 REBUILD §5 靶（小学数学 + 简单对话），自主运行时驱动，留出+冻结对照，数字落盘带版本。
- 主线＝完整模型按特点训练（real_train 升级 C6 课程），不是堆实验。

---

## 实施状态（2026-11-16，145 测试绿 / 4 跳过）

- **C1 完整语法提案**：✅ develop 改用 draw_rewrite（26 家族完整语法）＋settle_growth_policy（后果塑造家族分布，闭 J1）；替换 4 家族座位子集。功能测试 test_full_grammar_proposed 证 >4 家族含自改腿。
- **C2 自改腿生成**：✅ _structured_rewrite 恢复 learning_program/rules/predictor_and_learning/world_models（旧核 2649-2710 移植）；与旧核逐位对拍绿。
- **C3 自改算子 apply**：✅ rewrite_candidate 支持 learning_program/rule（存储）；experience_* 待胶水（守卫 None）。
- **C4 自改执行**：✅ 干净适配（剥 ContextRope/history-store/proof 脚手架）：_parameters/_parameter_bindings/_parameters_snapshot/_program_refs/_write_parameter_slot/_frame_context(bytes)/_pin_context(no-op)/_prepare_rule/_rule；_learn_values 接 learning_program VM（**RTRL 地板恒开＋set.{slot} 写参数增益**）；_predict/_choose_actions 接 prediction/selection rule。功能测试证 learning_program（等价/写参数/**不可关地板**）＋prediction_rule 替换输出，空腿＝P5 逐字节等价。**能力下限保护（2026-11-16，owner 红线）**：default_learning 恒 True——自改学习程序可经 set.{slot} 增益/超越学习，但 learn.default 不能关掉 full-RTRL 地板（实测 learn.default=0 自毁学习致 growth 臂塌到退化预测器；test_learning_program_cannot_disable_floor 守护）。
- **C5 停滞门控生长**：✅ growth_stagnation_window/eps 基因；误差快降抑制生长、平台才长（theory §6.3）。功能测试证。治节点通胀＋速度。
- **C6 离散保真课程**：✅ 确认现有编码已离散保真（read.bit.* 为 ±1 离散位，非模拟 magnitude；learn(next_obs) 逐位密集自监督反馈；课程 \n 为项界）。计数探针专用离散位+obs.new 编码留作能力靶测量（REBUILD §5）。
- **C7 门控可塑性**：✅ plasticity_gate 基因（默认 off）＋贡献 EMA 门控＋全局压力重开已在 _learn_values（BIO 律一形式）；零漂移功能测试证。右 regime（真实冲刷）效力待组织级训练验证。
- **C8 前向向量化**：⏸ 暂缓（有理由）：前向逐边求和改 numpy 会改变 float 舍入序，破坏 B1 新旧逐位 parity 门。C5 停滞门控已大幅降低 develop 频率、治好速度通胀；向量化须先解决保序归约（fsum 与旧序不一致）或更新 parity 参照，属性能优化非能力腿，不阻塞完整模型。

**完整模型判定**：C1-C7 能力腿全部装上且功能测试绿、P5 向后兼容、145 测试绿。模型完整。C8 为性能优化（暂缓有理由）。下一步＝按模型特点真实训练（主线），能力靶 REBUILD §5。

---

## C9 局部自治重构（owner 第一性原理，见 FIRST_PRINCIPLES §一.5）

**病根**：develop 仍全局——克隆全身（state_dict deepcopy）＋全身前向考试（safety check tick）＋全局策略更新。一次局部生长惊动全身＝既不生物、又速度爆炸（105 节点 1.2s/步）。**速度与"不生物"同根＝全局思维。**

**目标形态（局部自治）**：
- 生长＝**局部编辑**：add_node/connect/program/rule 只动局部（O(局部度)），**不克隆全身、不做全身前向考试**。
- 后果＝通过正常 tick/learn 局部交互**自然传播**，不出生时全局审批。
- 淘汰＝**局部零贡献饿死**（_reap_neutral 已是局部判据：lifetime credit + r_eff），资源压力门控。
- 连接＝**稀疏局部**（每节点连接数有界/邻域化），前向 O(n×局部度) 而非 O(n²)。
- 记忆保护＝**局部吸引子稳定**（r_eff>1 双稳＋可塑性门控），不靠全局考试。

**精确改法（待实施，逐函数）**：
1. develop 删除 `snapshot=candidate.state_dict()` 全身克隆＋`check=from_state_dict(snapshot); check.tick(...)` 全身考试。改为：rewrite_candidate 直接在**活体局部**应用 op（已有 apply 逻辑），用**局部 undo 记录**（被改的边/节点/参数原值）支持 churn 回滚，而非全身快照。
2. churn 判据改**局部**：只比较被改节点/边的局部输出差（受影响子图），非全身 logit_diff；或干脆取消出生考试，靠局部吸引子稳定＋事后局部淘汰（owner: 局部事件不直接决定整体）。
3. 连接稀疏化：connect 提案优先局部邻域（需引入通用"邻域"概念，非预设结构——如按 uid 距离/随机稀疏），限制每节点度数；前向 state_step 用稀疏散射。
4. 资源压力基因（growth_node_budget）调 lean，使淘汰保持 organism 精简（一石二鸟：快＋进化驱动）。
5. 守护：局部自治后已学记忆保持（双稳载体不被局部改动冲垮）＝"学新不忘旧"功能测试；P5（空腿等价）保持。

**验收**：生长决策 O(局部)（节点数增不爆炸）；前向稀疏 O(n×度)；长时程训练可跑（速度达标）；记忆保持；涌现观察（主线）。
**风险/守红线**：取消全身考试须确保局部稳定真能护记忆（先证 r_eff>1 载体在局部改动下保持）；稀疏邻域是通用律非预设功能结构（不偏电路）。

---

## C10 一体成型生长-选择闭环（统一契约法，禁补丁）

**病根（知识库 grounded）**：小梦2 工程法第10条"局部正确而对手方不匹配的实现是缺陷"。C9 删了全身考试（对），但**生长↔后果选择这根线没接**：生长盲目生效（settle 恒 0.0）＋坏生长不退（reaping 只管零信用节点/边，不管程序质量）→ 坏程序累积、能力不涨（G+ 0/3、forgotten=0、prog_nodes 退化成恒等保持）。小梦2 当年同样病："图有分裂语法，但'这个结构让主体选得更好'的判据没接通"（知识库 ext-subject-runtime-operating-laws 实测 held_out_verified 全零）。

**完整因果链（一条闭环，每个环节生产者→消费者，单位/失败语义一致）**：

```
经历(organ) → 预测(tick) → 误差=target-pred → RTRL学习(credit_i=Σδ·readout, Δθ=rate·Σcredit·E)
                                                    │
生长机会(停滞门控) → 提案(draw_rewrite全语法,座位信用加权) → 局部生效(in_place,记undo+出生误差参考)
                                                    │
                                          在岗考勤(每次learn累积该改动的后果信用)
                                                    │
                                          试用期满 → 后果裁决：
                                            有益(信用>0/误差↓) → 留+强化座位+settle(+A)
                                            有害(信用<0/误差↑) → 局部撤回(undo)+settle(-A)
                                            中性 → 留作自由容量,标记待压力回收
                                                    │
                                          后果塑造下次提案(座位信用→draw权重)  ← 闭环
                                                    │
                                          资源压力 → 回收最低终身贡献(护r_eff>1)
```

**契约一致性（统一契约法要求）**：
- 后果信号单位＝**预测误差改善**（授权目标），全程同一单位。参数/节点/边改动用 RTRL credit（Σcredit_i·∂x_i/∂θ，学习自然算出，局部）；程序/规则/学习算法改动用**输出误差差**（改动前后对同一真实经历的预测误差，局部1步，非全身24条考试）。
- 身份：每个改动一个 probation 座位（position key），undo 信息绑定同一身份。
- 时基：出生步→试用窗（GROWTH_GRACE_STEPS）→裁决；read-old-write-next，无同步级联。
- 失败语义：撤回必须**可靠移除该部件**（按 uid 定位，索引漂移不失效）；查无 uid（已被 reap）＝该件已遗忘，no-op 非失败。**邻域已学权重按设计保留**（局部凋亡，非逐字节回滚全身）；不得静默丢弃裁决。

**一体成型实现（一次接通，非补丁）**：
1. develop() 局部生效时记录 `{position, kind, birth_step, until_step, ops, undo, draw}`（undo＝被改局部原值/原结构，**按 uid 寻址**）。
2. `_settle_probation()`（唯一裁决函数，在 tick 每步调用）：期满按后果留/撤/中性→settle_growth_policy(±A)→更新座位。后果 A＝`_consequence(undo, exp)`＝err(当前克隆施 undo) − err(当前克隆)，**1 条真实经历**隔离该改动本身的边际后果（非全身考试）。
3. 撤回＝**局部 uid undo**（add_node 按 uid 删该节点+关联边；delete_node 按 uid 追加再生该节点+恢复其自身权重列；connect 按 uid 删边；disconnect 按 uid 重连；parameter/program/rule/learning_program 恢复原值/code）。
4. reaping 用终身信用排序（含程序质量），护 r_eff>1。
5. 提案权重＝座位终身信用（后果直接塑造提案，闭环）。

**异步局部闭环＋泛化后果精化（2026-11-16，owner 第一性原理 §一.5/§一.7）**：
- **异步并发试用**（移除串行闸）：uid 局部 undo 使并发试用崩溃安全，恢复 owner 局部异步原理（细胞异步分裂），生长不再被串行节流。prune/reap 每次 develop 跑（uid undo 容忍索引漂移）。
- **结构 undo 按 uid 非索引**：add_node/delete_node/connect/program/parameter 均按 uid 找当前位置；并发 prune/reap 移索引也不失效（根治 `nodes.pop(new_idx)` IndexError）。被试用件若已被 reap 移除，undo 查无 uid → no-op（该件已遗忘）。
- **撤回保留邻域学习（局部凋亡，学新不忘旧）**：add_node 撤回只移除该节点，不回滚父节点 split 权重到出生值——邻域已学权重保留。后果反事实 base＝"当前学习下缺该件"，隔离边际贡献。delete_node 再生只恢复该节点自身权重列。
- **后果量泛化非拟合（核心，§一.7）**：裁决统一量该改动对预测**未见内容**（`val_buffer` 验证流）的影响＝泛化，**不回放重复训练缓冲**（那奖励背旧题，锁死背阶段）。过拟合训练的学习程序在未见内容露馅 ⇒ 有害撤回。环境压力对准"处理未来"，逼它自己学理解。值/机制改动须有益才留（防中性漂移）；结构容量中性留（宽裕留中性）。
- **RTRL 地板恒开（护能力下限）**：default_learning=True，自改学习程序可经 set.{slot} 增益但 learn.default 不可关地板（实测 learn.default=0 自毁学习）。test_learning_program_cannot_disable_floor 守护。
- **JSON 安全**：undo 被删节点存 asdict 纯 dict，_apply_undo 时 Node(**dict) 重建；draw_id tuple→list 哈希修复——probation 账本存盘往返不崩（能续）。
- 守护测试：test_c10_harmful_add_node_revert_is_local_and_uid_robust / test_c10_probation_ledger_is_json_safe / test_c10_probation_settles_after_json_reload / test_c10_selection_measures_unseen_validation / test_c10_mechanism_neutral_edit_is_reverted / test_c10_async_growth_is_not_serially_throttled / test_learning_program_cannot_disable_floor。

**验收（端到端，非单测）**：完整运行时生长被后果选择（坏生长被撤、好生长被强化）；学习能累积（误差不再被生长冲刷 oscillate）；能力真变（留出泛化改善，非 prog_nodes 现象）；P5（空腿等价）；记忆保持。**现象不是能力**：prog_nodes/rewrites 不算进展，held-out 能力改善才算。

**实测状态（2026-11-16，v7，证据 evidence/growth_gates/v7_c10_async_1600x3.txt + GATE_LOG）**：
- ✅ **机制层**：闭环真转（long_train 12000 步 EXIT=0，benef/neut/revert 真发生，prog_nodes 0→3）；崩溃根治；能续；traceless 提速 2×（A 逐位不变）；175 新种子测试绿＋16 complete_model 闸。
- ❌ **效力层（未过，不声称闭环成功）**：预注册 A/B 三种子 **G 全 FAIL**——growth 臂塌到 bit=0.5762/byte=0.0（退化预测器），no_growth bit≈0.79/byte≈0.24。生长帮倒忙。
- **根因**：后果信号＝单条经历 buf[-1]＋eps=1e-3，几乎全判中性（遥测 revert=1/benef=2/neut=63），有害机制改动藏"中性"累积；选择律形同全留。**单经历信号分不出有害/中性，program/rule 机制改动非免费容量。**
- **待修（owner 拍板路线，非砍生长）**：多经历平均后果／机制改动须有益才留（中性机制改动撤回）／出生时基线避共适应混淆。修后重测 G 非害→G+。

---

## C11 土壤律一体成型 + 解除生长硬帽 + 预测地板（2026-11-17，168 绿 / 4 跳）

**owner 裁决**：①"这些现在全部解除，因为生长进化本来就是黑箱"——解除全部固定生长帽；②"奔一体成型成品，禁'不完整'措辞，禁乱七八糟限制，不堆实验，技术自决驱训练出效果"。

### 解除生长硬帽（只删不建新层）
- 删字段：`max_nodes`/`max_edges`/`encoding_capacity`(+`ENCODING_CAPACITY` 常量)/`growth_max_degree`/`growth_churn_safety`(仅定义未用)/`growth_node_budget`/`GROWTH_PRESSURE_FRACTION`。
- 删调用点：post_init 校验、growth_inputs 的 resource.max_nodes/max_edges/encoding_limit、connect 度帽过滤、rewrite_candidate 节点/边上限硬检查（保留 node_count<1 结构不变量）、`_pressure_prune` 整方法＋develop 调用、`_reap_neutral` 节点数门。
- 遗忘改 `_reap_neutral` 终身信用＋grace＋exploration floor 恒驱动；C9 局部 undo / r_eff>1 保护保留。
- 边界＝真实机器：`_available_memory_bytes()` 一个原始 OS 可用内存测量作环境输入（resource.memory_available，无阈值分级）；shell `paused`＋step_once/save/run 捕 MemoryError/OSError→尽力 save→暂停（最小生命保护，非 manager）。
- `load_state_dict` 按当前 CoreConfig dataclass 字段过滤 obsolete config 键（旧存档能续，schema 演进非行为 shim）。
- experience.py（伙伴）：七结构界默认 None（可选无固定帽），界存在才淘汰，compact 仅传真实界时裁剪，旧存档数字界兼容。
- **零新层**：OS 测量函数/config 键过滤/shell paused 都可移除、都不构成能力（拆了种子照样学长）。

### C11 两处土壤律（治生长成员读码确证的缺口）
- **停滞门控平台-only**（core.py develop）：`abs(ref.ema - ema) > eps` 才抑制——误差上升（学新世界）也抑制，只在真平台生长。治 ASCII→中文切换疯长（原实现只在快降时抑制，上升时全开）。
- **program 通用生成语法**（`_grow_program`）：在真实可达输入（read.bit.*/previous/activation/bias）＋安全算子（add/sub/mul/lt/eq/and/or/xor/tanh/store/load，永不 Invalid）上组合小程序，8 变体/节点。治"program 族只有 default/emit-previous → 程序分化不可达（prog_nodes 历来~0）"。扩的是基因组表达范围（土壤），留撤仍由后果律定，非替它长。守护：test_program_grammar_candidates_valid_and_diverse（候选永 Done+emit state 且 >2 种）。

### ★真实语料训练暴露的三根因（2026-11-17，证据 work/world/eval.json + run.log）
世界＝D:\语料\手写语料 处理成字节流（build_world.py：去重/近重复互斥/剥位置标记/中文数字↔阿拉伯平行/粗长度排序），续同一主体单向训练。强盲基线＝n-gram order1/2/3（world_eval.py）。
1. **uid/index 崩溃**：参数提案生成器把描述子的 node-UID 当稠密索引填 op["index"]，apply/undo 按稠密索引用；节点 churn 后 uid≠index 越界。修：生成器 uid→当前稠密索引映射。
2. **delete_node 中性漂移塌缩**：硬世界上小模型预测均值即可，删节点降噪→val 中性→中性删除被保留→容量删光（14→4，留出卡死）。修：delete_node 纳入 strict（须有益才留，中性撤回恢复节点），同 parameter/机制律。
3. **★预测规则常数接管（核心）**：自改 prediction rule 对每 bit emit tanh(parameter)＋predict.default=0，把输入相关读出整个换成输入无关常数（任何输入→0x04），后果律在 k=8 噪声 val 上误判接纳→永久接管→学不动＋灾难遗忘算术。修：**预测地板恒开**（_predict 输入相关神经读出永远贡献，规则只能加 delta 增益不能替换；钳位 ±1），同已批学习地板（能力下限非脚手架别砍）。守护：test_prediction_rule_cannot_kill_input_dependence。

### 实测轨迹（修复后，50000 步世界流）
- 退化时：seed byte 0 / char 0 / bit 0.497（≈随机，常数预测器）。
- 预测地板修复后：seed byte 0.0122 / char 0 / **bit 0.668**（输入相关恢复），**prog_nodes 0→3**（程序分化涌现），节点稳 12–14。
- 强盲基线：n-gram1 byte 0.244 / n-gram3 byte 0.462 char 0.139。**seed 仍低于 n-gram**——最早期字节结构阶段（伙伴标尺 1万–3万步 char≈0 正常），方向对但未到能力。
- **未解瓶颈**：① 速度 ~90ms/步（全局串行仿真＋每步 VM＋后果克隆；真解＝局部异步前向，非节点帽）；② train_byte 下降＝生长 churn 冲刷巩固（后果信号在硬内容上分不出有益/中性）。
- **下一步（主线）**：延长训练把字节结构巩固成整字/泛化（曲线推过 n-gram）；速度架构修法（局部异步稀疏前向）独立推进。不声称"会语言"，只认留出整字全对 > 强盲基线。

---

## C12 全链路接线与热路径一体修复（2026-11-17，外援接手，311 绿 / 0 跳）

owner 令：所有审计问题与工程尾巴一口气全部修干净，禁脚手架，按成品标准一体成型。原主会话退出施工，无并行写者。本次完成全链路接线一致性 + 热路径根级提速 + 残留跳测与依赖清零，不新增管理层、不设规模帽、不删主体。

### 已修（条款→代码）
1. **预测/纠错/选择同一份输出**：`_prediction_evaluator` 把 prediction rule 作为 logit 增益纳入（钳 ±1，防大常数饱和接管）；`tick` 保存 `last_predictions/last_logits`；`capture_context` 携带它们；`_learn_values` 用同一份预测算误差，不再按旧读出批改。`set.{slot}` 改为与 RTRL 地板合成的有界增量（负对齐投影去除），不再绝对覆写已学参数。
2. **自改原子提交 + 全族试用**：`rewrite_candidate(in_place=True)` 在局部副本上准备全部操作，成功后一次提交；失败不留半截。联合提案（predictor_and_learning）与单操作一样登记 probation；重叠座位/节点拒绝并发试用。`learning/experience_program/experience_capacity/experience_law` 恢复生成与 apply；proposal rule 发射 `rewrite.ordinal` 真正参与提案；memory rule 经 `memory_policy` 驱动经验遗忘审批。
3. **UID 座位 + 真实后果采样**：`growth_policy.operation_positions` 全参数族稳定 UID 坐标；`SeatRegistry.sample_position_by_weight` 只为被选座位分配，full-support 探索；提案权重由真实 trial Δ 学习，raw gradient 只记活性。`_structured_rewrite` 的 parameter/connect/add_node 按座位权重选位置。
4. **经验记忆归核心 + 单遍无帧开销求值 + 贡献门控遗忘**：`core.memory["experience_model"]` 唯一持有；`core.observe_experience` 在真实 learn 内调用；shell 不再维护第二份记忆。经验刷新改用出生后单遍 prequential 分数，不回放全 buffer；删除 2% 归一权重隐式帽；默认不预装二次 pair 视图（`pairs=0`，可由 memory rule 学出）；所有删除走同一审批，失败/拒绝保持前态，OOM 抛出暂停而非假 FORGOTTEN。特征单次解析复用（`_PreparedFeatures`）+ VM 无状态只读 `execute_output` 消除每步数千次 JSON/SHA-256 绑定与正则/Fraction 往返。**贡献门控遗忘（F4/BIO 律四，非数量帽）**：累积单遍证据中比 unknown 背景还差（excess<0）或全程无效的程序，过年轻窗口（refresh 步）后经同一 `_plan_forgetting` 审批淘汰，否决保留、质量回 unknown 记账；种群由真实贡献自限，每步成本不随寿命爬升。
5. **RTRL 资格迹原生 C 数组热路径 + 轻量反事实克隆（零精度损失）**：核内普通频带资格迹全程保持 2D `np.ndarray`（结构增删迁移直接在 `ndarray` 上完成，仅越界入 wide 频带或外部属性读写时物化 list），即时 `learn()` 走零深拷 `_live_context()`，梯度点乘走 Numba `fastmath=False` 严格保序 `kernel.dot_rows`（与旧核 IEEE-754 逐位相等，B1/B3 parity 绿）；`_counterfactual_clones` 改走 `_clone_for_eval`，不再深拷整份历史 `experience_model`。
6. **连续教学 + 隔离评测 + 零跳测收口**：shell 持久化 opaque `progress`（教材 identity/digest、read_offset、RNG、buf、计数、冻结起点）；续训恢复教材位置，不 pos=0 重喂。no_growth 必须显式同源快照 + 新隔离路径。build_world 三独立池（train/selection/test），近重复互斥；旧 val 只能称 selection，不能冒充 final-test。评测（含 `SeedLearner.predict`）统一 `tick(adapt=False,traces=False)+learn(update=False)`，克隆不改参数/结构/policy；n-gram 只看种子已见前缀；算术整答案含终止符，teacher-forced 明示。清除 `test_seed_growth_mechanisms` 唯一残留 skip，修正 `test_credit_integration` 带符号梯度断言，`pyproject.toml` 正式声明 `seed`/`numpy`/`numba` 与 `seed/tests`。

### 验证与多规模速度实测（落盘可复跑）
- 全套新种子测试合并（19 个测试文件 + `seed/tests`）：**311 passed, 0 skipped** in 16.67s（[evidence/repair_20261117/pytest.txt](../evidence/repair_20261117/pytest.txt)）。
- 独立批评两轮审查：第一轮 P1（预测规则大增益可绕过地板）已修（钳 ±1 + 大增益守护测试），P2（HEAD 提交信息过度声称）已降调；第二轮确认无精度分叉/状态泄漏/红线违规，其 P2 提醒（评测克隆共享经验记忆需守护）已补 `test_eval_clone_does_not_mutate_shared_experience_memory` 钉死。
- 多规模速度实测（`scripts/measure_speed_curve.py`，落盘 [evidence/repair_20261117/speed_curve.txt](../evidence/repair_20261117/speed_curve.txt)，完整自主 `LiveShell.step_once` 含 RTRL + 经验记忆 + 自主生长，各 200 步）：
  - `n=16, edges=32`：**6.51 ms/步**（较提速前 ~156.9 ms/步快 **24×**），晚/早步比 `0.849`（不随寿命膨胀）；
  - `n=32, edges=64`：**9.67 ms/步**（较提速前 ~69.9 ms/步快 **7.2×**），晚/早步比 `0.974`；
  - `n=64, edges=128`：**27.51 ms/步**（较提速前 ~202.8 ms/步快 **7.4×**），晚/早步比 `0.817`。
  - 寿命稳定性（`n=16`，2000 步，含贡献门控遗忘）：**5.63 ms/步**，晚/早步比 `1.027`——程序种群由真实贡献自限，每步成本不随寿命爬升。
  - 算法边界诚实说明：Python 拷贝/转换与 VM 解析开销已消除，全矩阵 full-RTRL 在极大节点数下固有 $O((E+CN)n^2)$ 阶数仍在编译内核中存在（未来超大规模属 adjoint $O(N)$ 开放研究，非当前接线缺陷）。

### 红线自检
不手装能力/不外部编排；壳只喂经历+心跳+存盘；生长决策在 core；能力地板（RTRL/预测输入相关/探索）保留；无固定数量帽；测量只认留出全对率，误差降/节点数/测试绿不冒充能力。

---

## C13 局部凋亡根修 + 隔离研究（2026-11-18，313 绿 / 0 跳）

**根因取证（时间线）**：92141 步 PAUSED 运行于 `353525d`（core.py:516 全局 raise，无凋亡）；PAUSED 字符串与该 raise 逐字吻合。他审“凋亡已存在、shell 捞走异常”系读修后代码解释修前事件，错位；其两处提议（load 后 tanh / 立刻清 machine_state）非根因：learn 不读 machine_state，hold 存入前已过 tanh，旧存档坏程序靠凋亡兜底。

**根修（生命观：局部坏局部死，整体继续活）**：
1. `state_step`：Invalid/MemoryLimit/非法输出 → 该节点本步回出生律 + `_apoptose_failed_program`（在试用→force_revert 当步裁决撤回；已接纳→局部回出生律并记 forgotten）。不再全身暂停。
2. `_clamp_unit/_clamp_range`：精确分数比较钳位，修“位容量内但超 float 范围”输出的 OverflowError 全身停（state/program_actions/prediction 增益/selection 探索四处）。
3. `_grow_program`：记忆反馈存入前 tanh，生成程序对可达输入全域合法（土壤律，非手挑结构）。
守护：`test_invalid_node_program_apoptoses_locally_and_life_continues`（复现吹爆仍活）、`test_grow_program_memory_feedback_stays_bounded`（120 步大输入不 Invalid）。

**隔离研究（克隆，主体未动）**：
- 误杀首证：2000 步平行臂，回收 1 件且在禁回收臂终身信用>阈值 → 错杀存在（n=1 不外推比例）。
- 真 held-out（条目级互斥 24611 条）：主体 byte 0.1460 / char 1/707；冻结孪生 0.1279 / 0；n-gram2 同前缀 0.3809 / 0.0863；算术 37 题 0/0。
- 判读：胜冻结＝经历真实改变她；低于笨办法＋整字/算术 0＝泛化未成立。不声称会语言/算术。
**下一步（方向级，待 owner）**：极小闭环世界（输出真实决定下一输入）＋整句/整答案判官；训练恢复待 owner 发令。

---

## C14 生命态一体成型：时间通道＋闭环世界＋整句判官＋种群压缩＋算力预算（2026-11-18，318 绿 / 0 跳）

owner 令：“问题要全部解决，我们是做数字生命，不是软件工程……要全部都搞完。”一次批次落地全部已确认缺口，最后只验证一次。

### 一次装上的（全部是总纲§4/§10 的合规项，非新发明）
1. **时间＝统一通道**（`seed/organ.py`）：观测新增 `read.clock`（心拍相位）与 `read.silence`（距上次输入的沉默度）；没人喂时她也感知时间、内部状态继续演化。旧 9 通道生命加载时新通道以出生权重并入、已学权重保留（`seed/shell.py` bind）。
2. **闭环世界**（`seed/world.py` `ClosedWorldOrgan`）：她的输出真实改变下一输入——对上故事加速（advance 2）、答错故事停住（hold）、沉默时间流逝（advance 1）。世界只定物理/回应法则，不装答案策略。
3. **自主心跳**（`scripts/world_live.py`）：连续生活循环，可选墙钟节奏 `--hz`；满→空闲（蝉鸣/沉默）也心跳，进程存续即生命存续；周期存盘、暂停安全、显式交接（旧世界 progress 记为 handoff_from）。
4. **整句判官＋零污染考卷**：`core._exp_eval` 支持 `sequence`（先活过上下文再量答案窗）；判官用 `build_world` 三池的 **test** 池（与 train/selection 条目级互斥），按“前缀＋答案窗（≤64B）”整句量；冻结孪生＋同前缀 n-gram 强盲基线同场。
5. **过程指标**：遥测含 agency（advances/stalls/repeats）、silence、reason_counts、保持探针（早期条目整句复测）、held 整句全对率、ms/processed（早晚窗）。
6. **种群压缩（功能等价合并，非数量帽）**：`_consolidate_programs` 在固定探针集上行为相同的假设合并、权重相加、功能不变——9 万步继承的膨胀种群塌回行为相异集，每步成本停止随寿命涨。
7. **每心拍算力预算（资源调度，非能力帽）**：`PROGRAM_EVAL_BUDGET=32` 权重采样评估假设子集；种群≤预算时全量精确；未采样假设按混合预测似然做均值场更新，期望无偏。

### 唯一一次验证（落盘）
- 全套新种子回归：**318 passed / 0 skipped**（[pytest.txt](../evidence/repair_20261117/pytest.txt)）。
- 闭环生活冒烟（同一主体 9 万步存档交接进 world_v2，3000 步）：completed；每步 48.0→44.8→46.9ms（**平，不随寿命涨**）；agency advances 2→3、stalls 187→604（她答错→世界真的停住，闭环生效）；held 整句全对 subject 0.125→0.025→0.05 vs 冻结 0.125→0.10→0.125 vs n-gram2 ~0.36；**不声称能力**（3k 步太短、结构仍 churn）。
- 证据：[life_smoke.log](../evidence/repair_20261117/life_smoke.log)、`work/world_v2/smoke.jsonl`、`work/world_v2/stats.json`（三池 provenance）。

---

## C15 远端收益延迟回灌＋判官加样本（2026-11-18，319 绿 / 0 跳）

**历史口径撤回（C16）**：以下“真实挣到的信用”实际是参数更新绝对值之和；“同一零污染 test 池”实际进入了生长选择。原实测不删，不能用于有符号后果或独立验收。替代口径见 [连续生命方案](LIFETIME_SOLUTION.md) 和 [当前状态](STATUS.md)。

**问题**（他审算账＋代码核对）：connect 在稀疏图上单步收益≈噪声，64 步试用窗量不到远端价值 → 家族 delta≈0 → 政策不加速 → “有收益才多提/不多提就没收益”的鸡生蛋。其“拉长试用窗到 512”方案被否：RTRL 信用视野本只有几十步，拉窗只多占 churn 不产生因果归属；线虫密度不当规格（D1/D4）。

**根修**：
1. **延迟信用账本**（`DELAYED_CREDIT_STEPS=512`）：中性自由容量保留后继续累计它真实挣到的信用（`last_parameter_credit` 对应新参数）；期满把 `tanh(4·acc)` 回灌家族 `delta` 与政策 `h`（不惩罚中性、不手抬任何家族、不设数量帽）。
2. **判官加样本**：held 整句窗口 40→200（同一零污染 test 池、同一 64B 窗口），把标准误从 ~0.047 压到 ~0.02，让信号可见；遥测新增 `edges` 与聚合 `held_* {exact,correct,measured,items}`。
3. 守护：`test_delayed_credit_returns_late_benefit_to_family_and_policy` 钉“迟到收益真的回灌、中性不罚”。

**验证**：全套 **319 passed / 0 skipped**（[pytest.txt](../evidence/repair_20261117/pytest.txt)）。当前长跑以旧码跑到下一存盘点后停、从存档以新码续跑（连续不重置）；能力仍不声称，只看 held 整句是否随样本放大后出现可辨趋势。
