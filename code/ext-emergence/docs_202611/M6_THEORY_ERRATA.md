# M6 理论冻结后、结果前勘误

日期：2026-11-01  
前提：本文件在任何 M6 机制结果/长期生态结果出现前建立。`m6-material-ecology-theory-frozen` tag 保留原始冻结历史，不移动。

## E1. 环境泵的“系统内注入”与“外部源消耗”必须分开

`M6_THEORY_AUDIT.md` Gate 4.4 曾把：

```text
E_external_injection = dm*(epsilon_high-epsilon_low) + pump_loss
```

称为世界系统的 external injection。这在记账术语上不精确：若 `pump_loss` 在世界边界外耗散，它不会进入世界可存储能量。

冻结后的正确分账是：

```text
Delta_E_system_stored = dm*(epsilon_high-epsilon_low)
E_external_source_draw = Delta_E_system_stored + E_pump_loss_external
```

因此世界内部能量审计使用：

```text
E_system_after - E_system_before
= Delta_E_system_stored
- explicit_internal_dissipation
```

如果同时审计外部源，则另报告：

```text
E_external_source_draw
= Delta_E_system_stored + E_pump_loss_external
```

不能把 boundary loss 加进 world stored-energy increase。

此勘误不改变任何生命动力学、物质流、mutation law、生态通道或参数选择，只修正能量审计边界定义。

## E2. 程序控制的 material potential 不是免费势场，必须显式耗 work energy

冻结理论 P5 允许 genome 输出局部 `material potential` 并由 potential difference 驱动接触/junction 物质流。如果任意非零 potential 可以免费长期维持，则程序可建立一个无能量来源的主动泵，造成“看似捕食/供养、实为免费驱动物质”的伪生态。

因此实现必须区分：

```text
被动界面通透性：由 barrier / surface work / junction geometry 决定
主动 material potential：由 genome 输出，但维持非零幅度显式消耗 work energy
```

每步实际 material potential 在进入 pairwise flux 前先经过能量约束：

```text
cost_potential = c_mu * sum_k abs(mu_i[k])
```

若 body 当前 work energy 不足，则所有 `mu_i[k]` 按同一比例缩小到可支付范围；实际支付计入内部耗散。

这不规定物质应该流向谁，也不增加任何捕食/合作规则，只封闭“主动运输势从哪里得到做功能力”的能量来源。

同理，`interface barrier` 与 `surface work` 的实际幅度必须在进入接触/junction 物理前先按各自显式成本做同样的能量约束。

## E3. 程序控制的 work-energy potential 也不能是免费主动泵

冻结接口保留了 `junction/bond work-energy potential`。如果 genome 可以零成本任意设定该势，再由势差直接决定 work-energy 流向，那么一端可以用一个免费的控制量长期把另一端的 work reservoir 拉向自己；这与 E2 的免费 material-potential 漏洞同构。

因此实现必须在 junction energy flux 之前对每个现存物质结构的实际 work-energy potential 做显式能量约束：

```text
cost_energy_potential = c_e_mu * abs(mu_energy_i)
```

并与 barrier work、surface work、material potential 使用同一类“当前能量不足则按比例缩小实际控制幅度”的规则。实际支付进入内部耗散账本。

随后 junction energy flux 仍然只是：

```text
existing work energy at donor
        -> receiver work energy + explicit transfer loss
```

不得因为设置 potential 而产生任何新能量。

此勘误不规定谁应该给谁能量；它只要求所有由 genome 主动维持的非零输运势都有可追溯的做功来源。

## E4. hereditary-fragment transfer 的有限并发与片段粒度

冻结理论要求 HGT 使用有限带宽普通 instruction copy，但没有写死一个 body 同时可接受多少条独立写入流，也没有写死单次 fragment 的长度。若等看到生态结果后再决定，会给 HGT 强弱留下事后调节空间。

在任何 M6 HGT 结果出现前预注册：

```text
fragment length ~ Uniform({1,2,3,4}) instructions
one open fragment-copy stream per receiver body
```

`1..4` 与已冻结的 segment-duplication 粒度一致，不另造一套“有利基因长度”。

若同一可编程 receiver 同时存在多个可入流界面，receiver 的单一 copy stream 选择**当前绝对 hereditary drive 最大**的来源；完全相等时用稳定 PID 排序，只为确定性，不进入任何生命输入。这个限制解释为每个 body 有有限 heredity-write bandwidth，而不是物种兼容或配偶选择。

一旦 fragment copy 开始：

- 必须在原接触/junction 仍存在且 source PID 未变化时才能继续；
- receiver 每复制一条 instruction 支付冻结的 `fragment_copy_cost_per_instruction`；
- source instruction 不删除；
- copied word 使用与普通 heredity copy 相同的 point-error + channel-remap 法则；
- fragment 全部复制完之前不得部分改写 receiver 的正在执行 genome；使用短暂 copy buffer，完成后一次提交；
- insertion 与 replacement 在开始时 50/50 无偏决定；capacity 不足只阻止该 insertion 并计数，禁止偷偷改成 replacement；
- insertion 新增的 persistent-state slots 初始化为 0，原有 state 随原 instruction 一起平移；replacement 不重置已有 state。

这只冻结信息复制的低层并发/原子性，不定义 HGT 对接收者是有益、寄生还是融合。

## E5. hereditary potential / permeability 也是主动界面控制，不能免费

冻结 reaction-v3 允许 genome 输出 `fragment_potential` 与 `fragment_permeability`。与 E2/E3 相同，如果这两个量可以零成本长期维持，则遗传材料界面本身仍存在免费主动控制源。

因此在任何 HGT 候选选择之前，所有现存物质结构必须与其他界面控制一起支付：

```text
cost_fragment_control
  = c_frag_mu   * abs(fragment_potential)
  + c_frag_perm * max(0, fragment_permeability)
```

若当前 work energy 不足，则 barrier / surface work / material potential / work-energy potential / fragment potential / fragment permeability **全部按同一个比例缩小**，不能优先保某一类控制量。实际支付计入 `explicit_energy_dissipated`。

任何 `STRUCTURE` 都只执行自己当前物理存在的 genome prefix；`EMPTY` 没有物质载体，也不执行 genome。construction relation 是否仍打开不改变这一点。

这项成本只支付“建立遗传界面控制量”；真正复制 instruction 仍由 E4 规定的 receiver 再逐条支付 `fragment_copy_cost_per_instruction`，两层不得合并或漏记。

## E6. hereditary drive 的精确定义与边界失败语义

为避免以后根据 HGT 多少调公式，在任何 HGT 机制结果出现前冻结接口驱动：

对一个真实瞬时 contact 或 persistent junction `(a,b)`：

```text
pa = clamp(max(0, fragment_permeability[a]), 0, 1)
pb = clamp(max(0, fragment_permeability[b]), 0, 1)

herit_conductance = physical_interface_permeability * pa * pb
drive_ab = herit_conductance * (fragment_potential[a] - fragment_potential[b])
```

`drive_ab > 0` 表示 `a -> b`，`drive_ab < 0` 表示 `b -> a`。不存在 species/identity/fitness 项，也不额外设一个按结果调节的 HGT threshold；有限速率来自 E4 的单 receiver 单 stream、1..4 instruction fragment、有限 copy bandwidth 与逐 instruction 成本。

同一 pair 同时有 direct contact 和 junction 时，它们是两个真实物理界面候选；receiver 按 E4 的最大绝对 drive 规则选择，完全相同时先比较 source PID，再比较 interface kind/slot 作为纯确定性排序。

一次 session 开始时先无偏确定 fragment length `L_f ~ Uniform({1,2,3,4})`、source start、receiver position 与 insertion/replacement mode。边界规则：

- 若 `L_f > source genome length`：本次候选不开始，不重新抽更短片段；
- insertion 若 `receiver_len + L_f > genome_max`：阻止并累计 genome-capacity counter，禁止改成 replacement；
- replacement 若 `L_f > receiver_len`：本次候选不开始，禁止改成 insertion；
- 已开始 session 若原 interface 消失、source PID 改变、任一端的真实物质载体消失（slot 变为 `EMPTY`）、双方 hereditary permeability 归零或 drive 反向/归零：session 中止；buffer 丢弃，已经支付的 copy work 不退款；
- session 全部复制完成前，receiver 正在执行的 genome 不变；完成后一次原子提交。

这些规则只冻结局部信息运输的物理/计算边界，不判断 transfer 是否有利。

## E7. 完整 M6 同步 step 的因果边界必须唯一

M6 的 primitive 已经多到不能靠实现文件的调用顺序隐式决定因果。为避免同一步内出现 reaction 自己读到自己刚写的结果、HGT 级联传播或新生体瞬时完成复制，在任何完整 M6 world 结果出现前冻结以下同步边界。

一步 `t -> t+1` 的语义顺序为：

1. **外部世界输入**：环境 pump、固定世界耗散的 step buffer 初始化；
2. **步初派生场**：由步初 body 位置/质量派生 presence、free-material gradient、signal gradient；
3. **步初局部物理输入**：由步初几何、上一步已提交的表面输出与 junction graph 计算 contact/junction pressure/signal/load/force；
4. **reaction read-old / write-current**：每个 `STRUCTURE` 当前已存在的 genome prefix 只读上述步初输入、步初 field 与旧 persistent state；scratch 可在同一 genome 顺序内使用；persistent state 先按真实 write work 可支付比例缩放，再统一提交；
5. **当前局部动作付费并提交**：signal/substrate write、environment<->body transport、内部 chemistry、detrital uptake；所有主动界面控制按 E2/E3/E5 先付费再进入 pair physics；
6. **当前 interface topology**：旧 junction 按当前付费控制更新/断裂，随后允许近距离新 junction 建立；再按当前质量/屏障重建直接 contact 与 junction mechanics；
7. **当前 pairwise 守恒流**：direct contact 与 junction 的物质流共享同一 donor 库存；随后 junction work-energy flow；
8. **已有 HGT session 推进**：只允许 step 开始前已经存在的 fragment session 在当前仍有效的原 interface 上复制有限 bandwidth；完成的 buffer 随后原子提交。该提交不会影响本步已经执行完的 reaction，只从下一步开始影响行为；
9. **新 HGT session 登记**：在当前 interface 上按 E6 选 candidate 并建立 session，但**本步不复制任何 instruction**，最早从下一步推进；因此一条刚收到的 hereditary fragment 不可能在同一步继续向第三体级联；
10. **运动**：reaction 只产生主动推进请求；运动阶段先用当前 `work_energy` 支付并连续缩放主动推进，再叠加 contact/junction 被动力与环境噪声，最后得到位移。construction relation 是否打开不改变运动资格；
11. **已有 construction/copy 关系推进**：只有步开始前已存在的 construction/copy 关系可在本步复制 hereditary instructions、接收 builder allocation；每个成功复制的 instruction 从下一步进入可执行 prefix；完整 copy 只解除关系，不触发生命“激活”；
12. **新 construction 登记**：移动后的可编程结构可按正的 build request，从自身真实物质中连续切出最多 `construction_seed_cap_mass` 的局部 compartment；实际量受请求幅度、库存与可支付搬运功共同限制。新关系本步不复制；
13. **维护/结构泄漏**：每个 `STRUCTURE` 按真实身体质量支付 maintenance；不足部分连续转化为被动物质泄漏，只有身体物质真正降到 0 才释放 slot。运行时不存在“死亡相位”切换；
14. **扩散/时间提交**：当前 signal field 扩散衰减，交换双缓冲，`t += 1`。

关键禁止项：

- reaction 不能读取本步自己刚产生的 contact/material/HGT 结果；
- 新 HGT session 不能同一步复制；
- 新 construction/copy 关系不能同一步复制；
- HGT 原子提交后的 genome 不能在同一步再次执行；
- HGT/构造都不能在同一步形成任意深度的信息复制链。

### E7.1 原 interface 身份

HGT session 对 direct contact 与 junction 的“原 interface”定义不同：

- direct contact 是由几何每步重新派生的 pair interface，因此以 `(source PID, receiver PID, contact-kind)` 作为持续条件；contact 数组 slot 不是物理身份；
- persistent junction 本身是有持续状态的物理 edge，因此 session 必须同时记住原 junction edge slot。若该 edge 消失，即使同一 pair 本步新建了另一条 edge，也必须中止旧 session；新 edge 只能在 E7 第 9 阶段建立新的 session。

这只保证物理因果连续性，不给任何 pair/species 特权。

## E8. 取消生命阶段状态机：运行时只有结构存在/不存在

长期世界审计暴露出一个根本设计错误：旧实现曾把 `NASCENT / ACTIVE / INERT` 当作生命阶段，并据此决定 reaction 是否执行、什么时候“激活”、什么时候“死亡”。这让引擎替物理过程做了生命判定，与 M6 的基础世界原则冲突。

E8 取代 E5/E6/E7 中所有阶段性措辞，并冻结最终结构模型：

1. **运行时槽位只有 `EMPTY / STRUCTURE`。** `EMPTY` 表示没有物质载体；`STRUCTURE` 表示该槽里存在真实物质结构。运行时不再创建 `NASCENT`、`ACTIVE`、`INERT`。旧 checkpoint 中数值 2/3 只作为历史格式读取，并在载入时迁移为普通 `STRUCTURE`；它们不进入新动力学。
2. **construction 是关系，不是阶段。** 新结构从 builder 切出第一份真实守恒物质后，立刻就是普通 `STRUCTURE`。是否仍在复制只由 `builder_slot / builder_pid / copy_progress / copy_target_len` 等关系字段表示，不改变它能运行哪些物理过程。
3. **已有多少程序，就运行多少程序。** hereditary copy 逐 instruction 支付真实 copy work；每成功复制一条，child 的可执行 genome prefix 就实际增长，并从下一同步步开始参与 reaction。不存在“整条 genome 完成后统一开机”。copy 完成只关闭 construction relation。
4. **不存在激活质量与构造门槛。** `min_active_mass` 和 `construction_threshold` 从模型中删除。`build_effort` 是连续构造请求；实际切出的初始物质量由请求幅度、builder 真实库存、固定点分辨率、局部几何和可支付搬运功共同决定。`construction_seed_cap_mass` 是单步运输上限，不是最低出生质量。
5. **builder 消失不会杀死 child。** 原 construction relation 关闭；child 已经获得的真实物质、work energy、已复制 prefix 与内部状态继续存在。没有 construction timeout、退款、清空 slot 或亲本依赖死亡规则。
6. **没有引擎级死亡状态。** maintenance 是连续物理成本。结构能付多少就付多少；未支付比例导致连续被动物质泄漏，速率受 `structure_leak_cap_mass` 这个世界传输速率上限约束。只有真实身体物质严格降到 0，槽位才变 `EMPTY`。暂时没有 work energy 只意味着当前付不起某些过程，不意味着“死亡”。
7. **无程序/低能量结构仍是同一种结构。** 观察者可以把某些几乎不再维持自身、正在泄漏的结构描述成“残骸”，但动力学不因此切换规则。contact、junction、物质交换和被动力仍由同一套物理方程决定。
8. **所有主动控制先付费再生效。** persistent-state write、material/work-energy potential、barrier、surface work、fragment controls、主动推进等都先根据当前 work reservoir 计算可支付比例，再提交实际幅度。禁止“先做动作，再象征性扣费”。
9. **移动是做功产生的连续推进。** reaction 的 `force_x/force_y` 只表示主动推进请求；运动阶段先按 `movement_cost` 从当前 `work_energy` 支付，不足则连续缩放推进幅度，0 work 则没有主动推进。该 work 可以来自本步之前已经完成的体内降势化学。contact/junction 机械力和环境噪声是世界被动力，不从主动 work pool 扣费。
10. **生命周期不再是程序输入。** body-presence、局部物质、能量、速度、接触、junction、场梯度等都来自真实物理状态；程序看不到 species/lineage/“幼体/成体/残骸”标签。
11. **有限速率、容量和数值分辨率仍然保留。** copy bandwidth、运输 cap、几何作用距离、固定点 1 microquantum、数组容量等只表示世界或计算的有限资源，不得被解释成生命资格门槛，也不得根据生态结果追加特殊例外。

因此 E8 之后，M6 不再定义“生命什么时候开始或结束”。世界只定义物质结构、能量、几何、守恒、有限速率与过程成本；一个结构能做什么，只由它此刻真实拥有和真实可支付的东西决定。

## E9. construction 时序去除隐含“最小出生质量”

长期世界在 E8 之后仍暴露出一个离散时序错误。E7 原顺序把“新 construction 登记”放在 maintenance 之前，同时 newborn 的 `work_energy` 从 0 开始、new relation 又规定本步不复制。于是 newborn 在它第一次可能执行 hereditary prefix 以前，就先被收取了一个完整步长的 maintenance/leak。

这不是连续维护物理的自然结果，而是 operator ordering 人为制造的生命资格门槛。以正式 baseline 的固定点参数为例：

```text
material_scale = 1024
structure_leak_cap_mass = 0.01
construction_seed_cap_mass = 0.08

leak_cap_micro = floor(0.01 * 1024) = 10
seed_cap_micro = floor(0.08 * 1024) = 81
```

这里的 `floor` 是物理上限在固定点账本中的定义，不是近似选择：若参数语义是“最多 `C` 质量”，允许的最大整数微量必须满足 `q/S <= C`，因此唯一正确的离散化是 `q_max=floor(C*S)`。普通状态量可以按最近微量量化，但任何 maximum/cap 禁止用 round 后越过声明上限。

newborn 在旧顺序中的第一瞬间满足：

```text
seed_micro > 0
work_energy = 0
maintenance_cost = seed_mass * maintenance_per_mass > 0
paid = 0
shortfall_fraction = 1
release_micro = min(seed_micro, 10)
```

因此任何 `1 <= seed_micro <= 10` 的真实结构都会在**出生同一步**被完全泄漏，连下一同步 reaction 都到不了。因为

```text
seed_micro = floor(clamp(build_effort,0,1) * 81)
```

旧时序等价地产生了：

```text
survive_birth_step => seed_micro >= 11
                    => build_effort >= 11/81 ~= 0.135802...
```

这与 E8 的“`construction_seed_cap_mass` 只是运输上限、不是最低出生质量”直接矛盾。更一般地，即使 seed 大于 leak cap，旧顺序也会让 child 在 newly copied prefix 第一次可执行以前先承受维护损失，因此把 genome order 之外又叠加了一个引擎时序门槛。

E9 对 construction 尾部时序作如下唯一修正，并覆盖 E7 中 construction/maintenance 的旧第 11–13 项：

1. **已有 construction relation 正常推进。** 只有步开始前已经存在的 relation 在当前 reaction、interface、movement 完成后继续接收 builder material，并复制有限 `copy_bandwidth_instructions`；每条复制照常先支付 `copy_cost_per_instruction`。本步 reaction 已经结束，所以这些新 instruction 最早从下一同步步执行。
2. **随后执行 maintenance / structural leakage。** 此时所有在本维护积分区间内已经存在的 `STRUCTURE` 一视同仁按质量支付维护；不足部分按连续泄漏律释放物质。没有按年龄、parent、construction 状态或 genome 长度豁免任何结构。
3. **maintenance 之后才登记本步新 construction。** builder 只能用维护后仍真实拥有的 material/work 创建 target。newborn 是在本维护积分区间结束以后才出现，因此本步不再凭空收取一个完整步长 maintenance；它从下一物理步开始与其他结构遵守完全相同的维护定律。
4. **construction start 可以立即预装一个有限 copy bandwidth。** 新 relation 建立后，在本步剩余阶段可从当前局部 hereditary template 物理复制最多 `copy_bandwidth_instructions` 条 instruction，逐条正常付 copy work；成功复制的 prefix 立即成为 child 已拥有的 genome state，但由于本步 reaction 已经结束，只能从下一同步步参与 reaction。
5. **不存在同一步信息级联。** new target 的初始 prefix 在本步不会执行、不会产生 build/HGT/interface action，也不会成为本步后续 reaction 的输入；construction start 之后只剩 observer-independent field diffusion/time commit。因此允许“物理预装”不允许 `parent -> child -> grandchild` 的同一步计算链。
6. **初始 copy 付不起就不伪造。** builder 有多少 copy work 就复制多少，0 work 可以得到 0-length prefix；这种 child 下一步是否能维持自己由真实物质、后续 builder 输运和其实际 prefix 决定。禁止为了保证存活而赠送能量、赠送指令或设置最低 seed。
7. **copy 完成仍只关闭 relation。** 若初始 bandwidth 已经覆盖全部 target genome，construction relation 当场关闭；body、material、work、genome state 不发生任何额外“激活”。

修正后的尾部因果顺序为：

```text
... current reaction / paid actions / topology / pair flow / HGT / movement
-> pre-existing construction copy + builder material allocation
-> finalize completed old construction relations
-> maintenance + continuous structural leakage
-> detach relations whose builder/carrier actually disappeared
-> new construction seed transfer + at-most-one-bandwidth initial hereditary copy
-> signal diffusion / buffer swap / t += 1
```

E11 进一步明确：本步 new construction 消费的是**步初已经冻结的 EMPTY-slot snapshot**；本步中途才释放的槽不在这里重建或加入，最早下一同步步步初才进入可分配集合。

这个顺序没有“幼体保护期”。区别只来自事件发生时间：在 maintenance 积分区间结束以后才形成的结构，不可能为它尚未存在的时间段支付维护；从下一步起它和所有 `STRUCTURE` 完全相同。

## E10. 物质载体强不变量与 construction 的空间局部性

E9 长期诊断继续暴露出两个同源的实现/理论缺口：**关系状态曾经比真实物质载体活得更久，construction relation 也曾经比它的局部几何作用域活得更久。** 这会产生两类不允许的幽灵因果：

1. 某个 body 可被环境释放、contact/junction 抽取或 construction allocation 精确抽到 `Q=0`，但 `phase` 暂时仍为 `STRUCTURE`，于是同一步后半段仍可能参与 energy flux、HGT、movement 或 copy；
2. construction target 初始位置虽然被 `construction_radius` 限制在 builder 附近，但 relation 后续 copy / builder material allocation 曾经不再检查距离，因此 parent-child 分开后仍可跨空间继续传物质和 hereditary information。

这两者都违反 E8 的核心定义：动力学资格必须由此刻真实存在的载体和局部物理关系决定，而不能由一个滞后的 bookkeeping flag 决定。

### E10.1 `STRUCTURE <=> Q > 0` 是强不变量

定义：

```text
Q_i = sum_k q_i[k]
```

M6 从 E10 起要求，在**每一个可能改变 body 总物质量且后续还有动力学读取者的提交边界**之后，都成立：

```text
phase_i == STRUCTURE  <=>  Q_i > 0
phase_i == EMPTY      <=>  Q_i == 0
```

由于 `q_i[k]` 是非负整数 microquanta，这里没有 epsilon、viability threshold 或近似比较。

任何 material commit 若把 `Q_i` 精确变成 0，必须在下一个会读取该 body 的因果阶段以前立刻退休载体。退休时沿用已经冻结的“无载体 work reservoir”能量规则，而不是创造新的死亡事件：

```text
E = max(0, work_energy_i)
E_detrital[x_i] += eta_leak * E
explicit_dissipation += (1-eta_leak) * E
work_energy_i = 0
phase_i = EMPTY
```

需要显式 reconciliation 的边界至少包括：

```text
environment <-> body transport commit
direct-contact + junction material-flow commit
existing construction material-allocation commit
new construction seed-split commit
```

内部 chemical conversion 不改变 `Q_i`，不需要额外 reconciliation。maintenance/leak 自己就是一个 material commit，继续在同一 kernel 内完成零载体退休。

一旦端点退休：

- 后续 junction work-energy flux 不能再读它；
- HGT session 必须按既有 phase/interface 有效性规则中止；
- movement 不再作用于它；
- construction relation 在再次传输前必须关闭；
- 槽位只能在后续 free-list rebuild 以后被重新使用，禁止同一步无限级联复用。

这不是“死亡状态机”。`EMPTY` 仍只表示物质载体已经严格为 0。

### E10.2 construction relation 是有限空间作用域内的临时物理通道

`construction_radius` 从 E10 起明确为 construction conduit 的**最大局部作用距离**，不仅是 newborn 初始位置的 clamp。对 builder `b`、target `c`，每次已有 relation 要继续 copy 或 material allocation 前必须满足：

```text
phase_b == STRUCTURE
phase_c == STRUCTURE
PID_b == stored_builder_PID
d_torus(b,c) <= construction_radius
```

其中 `d_torus` 使用与 contact/junction 完全相同的环形最短距离定义。任一条件失效则 relation 当场关闭：

```text
builder_slot[c] = -1
builder_pid[c] = -1
```

child 已经得到的 material、work、genome prefix 与 state 全部保留；copy work / transport work 不退款。禁止因为断开而清空 child、退款、传送物质或触发任何 life-state 规则。

新 construction start 已经保证 `d_torus <= construction_radius`。seed split 与初始 E9 preload 被定义为同一个局部 construction event：copy source 使用事件开始时仍真实存在的 builder hereditary state，seed transport 和每条 preload instruction 都照常支付真实 work；事件提交后若 builder 因 seed split 恰好 `Q=0`，立即按 E10.1 退休，仍打开的 relation 随即关闭。禁止让 0-mass builder 在后续阶段继续充当 copy/material source。

construction conduit 的寿命因此唯一确定为：

```text
until first of:
  hereditary copy complete
  toroidal separation > construction_radius
  builder carrier disappears
  target carrier disappears
```

`DST_BUILD_MATTER_ALLOCATION` 只在这条仍有效的 conduit 上继续搬运物质。copy 越长，局部 construction conduit 可能维持越久，因此 genome length 可以间接改变 parental-allocation duration；这是这里明确冻结的“复制时长 -> 构造通道持续时间”物理耦合，不是最低质量、成熟阈值或 hidden activation gate。

### E10.3 极小结构半径不设 `mass_floor`

旧冻结审计文本曾写过：

```text
radius = r0 * sqrt(max(mass, mass_floor))
```

E10 明确废止其中的 `mass_floor`。M6 已有固定点 material ledger，`1 / material_scale` 本身就是最小正质量分辨率；再给正质量结构一个额外几何下限会让 tiny structure 获得与真实质量不相称的接触截面。

最终半径唯一为：

```text
Q = sum_k q[k]
if Q == 0:
    radius = 0
else:
    mass = Q / material_scale
    radius = r0 * sqrt(mass / reference_mass)
```

因此 1 micro 的结构有很小但严格正的半径，0 micro 没有物质载体也没有半径。该式与 contact、junction、spatial index、observer 必须共用同一几何定义。

## E11. 槽位复用不是同一步事件：同步隔离、完整物质流与 64 位计数坐标

E10 已规定“槽位只能在后续 free-list rebuild 以后被重新使用，禁止同一步无限级联复用”。继续静态审计发现，当前实现把这个“后续”错误地实现成了 maintenance 后、仍处于同一个 `t -> t+1` 内立即 rebuild free-list。于是一个本步已经执行过 reaction 的旧载体若在后半步变成 `EMPTY`，同一内存 slot 可能在本步末尾立刻承载新 child。旧载体的本步 reaction outputs / history bookkeeping 仍位于该 slot，因而可能让 child 在同一个 serial construction pass 内再次发起 construction，直接违反 E9 的无同步级联边界。

这不是需要逐字段“清脏数据”的局部问题，而是离散时间积分与存储复用时序混淆。E11 冻结：

1. **本步 construction 可用 slot 集合只在步初冻结一次。** `t -> t+1` 开始时按当时的 `EMPTY` slots 重建 `free_units/free_count`；之后本步无论哪个物质过程让某个载体变为 `EMPTY`，都不得把该 slot 加回本步 free-list。它最早只能在下一同步步开始时进入可分配集合。
2. **不同载体之间必经一个同步边界。** 这不是 cooldown、幼体保护或新生命周期阶段，而是同步世界的内存所有权规则：在一个时间片中已经代表过载体 A、并参与过 A 的因果计算的 slot，不能在同一个时间片又代表载体 B。
3. **EMPTY 边界让旧关系在复用前自然失效。** 在下一次分配前，旧 construction relation 会因载体无效而关闭；旧 HGT session 会因 source/receiver/interface 无效而清空；旧 junction 会在 topology maintenance 中被 prune；current reaction outputs、`last_material_flow`、`last_junction_energy_flow` 等按其正常生产阶段被清零/重建。禁止靠一份不断扩张的“newborn 特殊清理字段表”修补代际隔离。
4. **construction material transfer 必须进入统一的上一时刻净物质流。** source 14 的定义是上一同步步所有真实守恒物质跨边界流的净和。因此 existing construction allocation 与 initial seed 都必须与 environment/contact/junction transfer 一样，在 builder 端累计负流、target 端累计正流；禁止 construction 绕开 `last_material_flow`。
5. **PID 是引擎内部载体代际键，不是程序输入。** slot 可复用，但 PID 不得在实验可达时间内回绕。M6 的 `pid`、`pid_counter`、持久 relation 保存的 PID 统一升级为 64 位整数；reaction 仍看不到 PID/species/lineage。
6. **同步 step 计数同时升级为 64 位 kernel/RNG 输入。** host 的 `engine.t` 本来就是无界 Python integer，但所有 M6 kernel 中参与时间、随机数与确定性分配的 `step` 不再压回 32 位。
7. **M6 使用独立 64-bit-counter RNG adapter。** 对非负 64 位 `step` 与 `pid`，先用精确整数商余拆成低/高 32 位，再用固定无状态整数混合把高位折入旧 32 位 counter hash。低 32 位范围内保持现有 deterministic stream；高位非零后必须改变 stream。禁止简单截断低 32 位导致周期重合。
8. **年龄不是每步递增的世界状态。** `age` 只用于科学观察，不能为了显示方便在 GPU 中维护一个会回绕的独立计数器。每个载体只保存 64 位 `birth_step`；当前年龄唯一由 `current_step - birth_step` 派生。初始 founder 的 `birth_step=0`；在 `t -> t+1` 末端创建的新载体记录 `birth_step=t+1`，因此刚创建时年龄严格为 0。reaction 和任何动力学都不得读取 `birth_step/age`。这样时间证据与同步 step 使用同一坐标系，同时删除一个无物理意义的逐步更新 kernel。
9. **64 位时间/PID 坐标域只允许非负整数。** `pid`、relation 中保存的 source/builder PID、`birth_step` 与同步 step 都属于坐标/身份值，不使用负数编码“无效”。construction 是否存在只由 `builder_slot >= 0` 表示；HGT session 是否存在由 `fragment_mode/source_slot` 表示；候选是否存在由 candidate slot 表示。无关系时对应 PID 存储归零。这样关系有效性与身份值正交，也避免把后端对负 `i64` host round-trip 的实现细节混入世界状态。旧 checkpoint 中的负 relation-PID sentinel 只在 checkpoint 版本迁移边界规范化为 0，不进入新运行时。

按 E10 后首个新世界的实测量级，约 `44 births/step * 30 steps/s ~= 1320 PID/s`。32 位有符号正整数上限约 `2.147e9`，约 18.8 天即可回绕；32 位 step/逐步 age 在 30 steps/s 下约 2.27 年回绕。对连续长期世界，这些都属于基础坐标/科学记录故障，必须在正式长期生态证据前根除。

## E12. construction 多模板遗传的结构骨架与逐 instruction 混源语义

M6 的 `hereditary template weight` 继承 M5 已冻结并实现的“新建 body 时允许多模板混合来源”能力。静态审计发现，文档只写了“多模板复制”，没有把**结构 mutation 的坐标骨架**和**每条 instruction 的实际 donor**之间的关系写死；若以后根据结果再决定，会给重组强度留下事后解释空间。E12 只把已经沿用自 M5 的现有动力学精确定义成理论，不改变代码或任何概率：

1. **construction start 只抽一次 scaffold donor。** 按 builder 自身与当前 junction 邻居的非负 `template_weight`，邻居再乘当前 junction strength，得到一次局部加权抽样。若总权重为 0，则只要 builder 自身有 genome，就回退为 builder。这个 scaffold donor 只负责给 construction event 定义 `base_len`。
2. **结构 mutation 计划在 construction start 一次冻结。** insertion / deletion / segment duplication / none 只抽一次，并基于 `base_len` 冻结 `target_len / structural position / duplication source+length`。复制过程中不会因为 donor 变化重新抽结构 mutation，也不会改变 target length。
3. **非随机插入位置的内容按 instruction 独立选择当前模板。** 对每个目标位置 `t`，在该 instruction 真正被复制的那个同步步，重新按当时仍真实存在的 builder+junction 局部模板权重抽 donor。因而一个 child 可以是多个局部 hereditary sequence 的 positional mosaic；junction 变化也可以改变尚未复制 suffix 的来源。这就是 construction-time multi-template recombination，不是 HGT session。
4. **结构坐标先映射到 scaffold base index，再映射到实际 donor。** 先由冻结的 structural mutation plan 得到 `base_idx(t)`；当前实现继承 M5 的确定性规则 `src_idx = base_idx mod donor_len`。因此不同长度模板仍可参与同一结构骨架，且没有额外 alignment state、species compatibility 或“选择最相似模板”。这条 modulo 映射从 E12 起属于明确冻结的 heredity law，不得根据生态结果改成 clamp/proportional/best-match。
5. **随机 insertion 不从任何 donor 读取内容。** insertion 位点生成一个语法有效的普通 reaction word；其余从 donor 复制的 word 再经过同源 point-copy error 与 channel-remap mutation。所有实际复制仍逐 instruction 支付真实 copy work。
6. **template weight 只决定局部复制来源概率。** 它不赋予 donor 所有权、父母身份、fitness 奖励或生命周期资格。construction conduit 的 material source 仍只有 builder；hereditary donor 可以来自 builder 通过当前 junction 可达的局部模板集合。

这样，`scaffold donor` 与 `instruction donor` 的职责不再含糊：前者一次性确定结构坐标系，后者在有限带宽复制过程中提供当前局部内容。E12 是对 M5→M6 既有多模板语义的理论显式化，不把当前 E11 长跑结果用于选择规则。

## E13. HGT 必须是连续局部信息通量，禁止双端许可门与 `drive>0 -> 满带宽` 开关

继续审计 E6 与更早冻结的 P9/P10 后发现一个理论自相矛盾，且该矛盾不依赖任何生态结果：P9 已明确禁止“双方某个控制量都必须 >0”这种双端许可规则，因为它把单边可达的新能力变成两边同时突变的平方概率门槛，也无法表达单边主动作用；但 E6 后来把 hereditary conductance 写成 `physical_permeability * pa * pb`，重新引入了完全同构的双端许可门。与此同时，现实现又把任意 `drive > 0` 直接登记成一个随后按完整 `fragment_copy_bandwidth_instructions` 复制的 session，使 `drive=1e-9` 与 `drive=1` 在复制速率上几乎等价。前者过度离散地关闭通道，后者又过度离散地打开满速通道。

E13 覆盖 E6 的 conductance/速率定义，但保留 E4/E5/E7 的单 receiver stream、原 interface 连续性、逐 instruction copy cost、buffer 原子提交与无同一步级联：

1. **真实 contact/junction 仍是必要物理界面。** 继续使用该 interface 已经由 barrier / surface work / junction strength 等低层物理得到的 `physical_interface_permeability in [0,1]`。HGT 不建立第二套几何接触规则。
2. **hereditary-specific opening 允许单边投入。** 两端已经付费后的非负 `fragment_permeability` 记为 `pa,pb`，其界面 opening 为：

```text
pa = max(0, fragment_permeability[a])
pb = max(0, fragment_permeability[b])
herit_open = clamp(pa + pb, 0, 1)
```

任一侧都可以投入打开 hereditary subchannel；双方投入可连续叠加到 1。另一侧若要抵抗，仍通过已经存在且同样付费的 physical barrier / surface mechanics 降低 `physical_interface_permeability` 或直接脱离界面。禁止再要求双方各自给出一个“同意位”。
3. **directional drive 仍由 potential difference 决定：**

```text
herit_conductance = physical_interface_permeability * herit_open
drive_ab = herit_conductance * (fragment_potential[a] - fragment_potential[b])
```

正负只决定方向；绝对值是连续的信息运输驱动力。fragment potential/permeability 维持成本仍按 E5 先付费，不能因为本次没有完成一整条 instruction 就退款。
4. **drive 不能再只是 binary session gate。** 每个 open receiver stream 增加持久的 `fragment_copy_credit >= 0`，单位为 instruction。原 interface 每个同步步仍有效且方向未反转时：

```text
normalized_drive = clamp(abs(drive), 0, 1)
remaining = target_len - progress
credit = min(remaining,
             credit + fragment_copy_bandwidth_instructions * normalized_drive)
```

`fragment_copy_bandwidth_instructions` 从此同时表示该接口每步最多能提供的 hereditary information bandwidth；不增加新的生态调参常数。credit 只属于当前有限 fragment，最多等于尚未运输的 instruction 数；超出当前 fragment 剩余容量的带宽不储存，也绝不带入下一 session。
5. **离散 instruction 只在 credit 足够时发生。** 一条 instruction 需要消耗恰好 `1.0` credit，并另外由 receiver 支付原有 `fragment_copy_cost_per_instruction`。当 `credit < 1` 时什么都不复制，但 credit 保留；当 work energy 不足时也不复制且不消耗 credit。单步实际复制数仍不超过 `fragment_copy_bandwidth_instructions`。
6. **credit 是数值积分状态，不是生命资格。** 它与环境 pump 的 fractional credit 同类，只是在连续信息通量与离散 instruction packet 之间做守恒积分。不存在人为 HGT threshold；任意正 drive 都会以与其大小成比例的速率积累信息运输能力，极小 drive 只会极慢，而不会瞬间跳到满速。
7. **session 生命周期保持 E4/E7 语义。** 新 session 本步只登记、`credit=0`，最早下一同步步积累/消费 credit；原 interface 消失、source PID 改变、任一载体消失、hereditary opening 归零或 drive 反向/归零时 session 立即中止，buffer 与 credit 一起丢弃，已支付 work 不退款。完成 fragment 后原子提交并清空 session/credit。
8. **候选竞争仍按当前正 drive 最大选择。** 完全相等继续按 source PID / interface kind / slot 稳定排序；这只是有限单-stream 的确定性仲裁，不是 fitness 或身份规则。

E13 的目的不是保证 HGT 一定出现。它只删除一个与 P9 原则矛盾的双端协调门，并让信息复制速率真正连续依赖低层物理 drive；若在这个因果闭合的世界里 HGT 仍不被选择，才是可解释的生态结果。

## E14. 计算域必须等于因果支撑域：性能实现不得扩大或缩小世界语义

M6 长期运行进入较大 GPU allocation 后，单纯把 body-local kernel 从 `range(N)` 改成 `active_slots` 并不能构成完整的性能理论。原因是 `N` 只是存储容量，而一次同步 step 同时存在四种完全不同的计算域：全局持久场、真实载体、真实 genome prefix、真实局部关系。把这些域混成“统一扫最大数组”会做大量没有因果用途的工作；反过来，把真正会在空区域继续演化的持久世界场稀疏化，又会改变世界本身。

E14 冻结性能实现的唯一允许原则：**给定完全相同的同步步初科学状态 `S_t`，工程实现只能改变派生量的计算方式和调度方式；提交后的科学状态 `S_{t+1}` 必须与冻结因果律一致。计算域只能缩到该量真实的因果支撑集，不能缩掉任何会继续演化的持久世界状态。**

定义：

```text
W = G^2                         # 全世界格点数
A = 当前步初 STRUCTURE 数
U = 当前步初至少有一个 STRUCTURE 的唯一格点数, U <= min(A,W)
L_i = carrier i 当前可执行 genome prefix 长度
Lsum = sum_i L_i
R = body-presence 卷积 stencil 中实际参与的格点数
E = 当前 direct-contact 数
J = 当前 persistent junction 数
```

正式 `192x192` baseline 中 `body_presence_radius=4`，离散圆形 stencil 满足 `dx^2+dy^2<=16`，因此 `R=49`。`genome_max_instructions=128` 只是存储上限 `LMAX`，不是每个结构每步都拥有 128 条可执行 instruction。

### E14.1 科学状态与派生缓存必须分层

以下属于**持久科学状态**，即使某格当前没有结构也可能在下一步继续自行演化，因此不能因“无人读取”而停止更新：

```text
free_material
detrital_energy
signal_current
persistent_substrate
body material/work/genome/state
persistent junction
construction relation
HGT session / fragment credit
time / PID coordinates
```

以下属于**派生量或一步 scratch**，它们不独立定义未来，只服务于当前 `S_t -> S_{t+1}` 的计算：

```text
active/free slot index
spatial membership / contact list / adjacency
body_presence_raw / body_presence / body_presence_grad
material_grad / signal_grad
signal_delta / substrate_delta
material_uptake_demand / detrital_demand / detrital_scale
reaction scratch / state_delta / action outputs
pair donor-demand scratch
```

派生量允许改变存储形式、只在真实读取位置计算、或完全内联，只要每个消费者最终看到的数值与冻结公式一致。checkpoint 不得把这些派生缓存当成新的科学状态。

### E14.2 全局持久场的不可缩域下界

当前世界中以下三个过程即使空格也有真实时间演化：

```text
environment pump                  : W
detrital decay                    : W
signal diffusion/decay            : C*W
```

所以在不改变物理方程的前提下，场计算至少存在：

```text
Omega((C+2)*W)
```

的全域工作。禁止为了性能把这些过程改成“只更新生命附近”“隔几步更新一次”“观察不到就冻结”，也禁止降低网格、降低通道或改变扩散频率来冒充实现优化。

### E14.3 局部梯度只能在真实读取点计算

当前 reaction 对 `material_grad` 与 `signal_grad` 的唯一动态读取都是 carrier 所在格点 `(iy,ix)`。两者又都是当前持久场的纯局部中心差分：

```text
grad_x(z) = 0.5 * (F(z+ex) - F(z-ex))
grad_y(z) = 0.5 * (F(z+ey) - F(z-ey))
```

因此“先给全部 `W` 个格点生成 gradient array，再让 `A` 个 carrier 取样”与“只在 `U` 个实际被读取格点执行完全相同的中心差分表达式”数学上和同步因果上等价。实现必须保持相同 torus 邻居、cast 和算术表达式；不得使用近似梯度、低分辨率梯度或时间缓存替代。

于是：

```text
material-gradient work : K*W -> K*U
signal-gradient work   : C*W -> C*U
```

且整张 `material_grad/signal_grad` 派生场可以从科学状态中彻底消失。

### E14.4 body-presence 只需要计算 reaction 真正采样的卷积点

定义步初质量沉积场 `M(z)`。冻结的 body-presence 是固定有限 stencil 卷积：

```text
B(z) = weighted_sum_{delta in stencil} M(z+delta) / weight_sum
```

reaction 对某个 occupied cell `z` 只需要：

```text
B(z)
B(z+ex), B(z-ex), B(z+ey), B(z-ey)
```

来得到 presence 与中心差分梯度。因此定义唯一采样集合：

```text
O = 当前 occupied-cell set
S = union_{z in O} {z, z+ex, z-ex, z+ey, z-ey}
|S| <= min(W, 5U)
```

只对 `S` 中每个格点按**与旧全图 kernel 完全相同的 stencil 顺序和 f32 算术**计算 `B(z)`，再给 `O` 中格点做中心差分，与先生成整张 `B` 再采样严格同因果。它不是近似卷积，也不改变 radius/stencil。

`body_presence_raw` 的旧值必须在下一步使用前逻辑归零。允许保存“上一步真正 touched 的 raw cell list”，只清这些旧 touched cells，再按 canonical active-slot 顺序沉积本步质量；因为未被上一步触及的 raw cell 已经为 0，这与每步清整张 `W` 完全等价。禁止让 stale raw value 进入任何 `S` 样本。

该项把主要卷积域从：

```text
R*W
```

降为：

```text
R*|S|,  |S| <= min(W,5U)
```

且在高密度极限 `S=W` 时自动退化为完整世界计算，不改变物理。

### E14.5 genome 执行域是 `L_i`，不是 `LMAX`

当前 reaction 的旧写法在多个阶段使用：

```text
for g in range(LMAX):
    if g >= L_i:
        continue
```

对 `eval_reactions` 和 persistent-state commit，这与：

```text
for g in range(L_i):
```

逐 instruction 完全等价，因为 `g>=L_i` 分支没有任何世界写入。

`scratch/state_delta` 的清理也只需要 `[0,L_i)`，理由不是“以后大概用不到”，而是同步时序保证：

1. 本步 reaction 只允许读写 `q<L_i`；
2. construction/HGT 导致的 prefix 增长发生在本步 reaction 结束以后；
3. 新增长度在下一同步步首次可执行以前，会先按新的 `L_i` 清理 `[0,L_i)`；
4. HGT insertion 对 `scratch/state` 的平移只处理当前真实 genome 区间，新插入 scratch 明确置 0；
5. newborn slot 的 genome/state/scratch 在创建事件中有明确初始化，不依赖旧 occupant 残留。

所以清理 `g>=当前 L_i` 没有任何可观察因果作用。禁止继续把 genome capacity 当作执行长度。

当前三个 reaction 阶段实际共有四次 genome-slot pass：clear 一次、eval 一次、state-cost 计算一次、state commit 一次。因此：

```text
旧工作量  = 4*A*LMAX
必要工作量 = 4*Lsum
```

这项优化保持 `g=0..L_i-1` 的原顺序，不能把 genome instruction 自身并行化，因为 scratch/state_delta 允许 instruction 间顺序依赖。

### E14.6 一步 scratch 使用 touched-cell 域，不使用全世界清零

对只由 carrier 在其当前格点写入的一步 buffer，定义 `O` 为当前 occupied-cell set。当前实现中的：

```text
signal_delta
substrate_delta
material_uptake_demand
detrital_demand
detrital_scale
```

其本步消费者只会在 `O` 中读取真实贡献，或把 delta 应用回对应 touched cell。允许在本步开始时只清 `O` 中会被读取/累加的位置，前提是：

- 同一 cell 内多个 carrier 的 f32 contribution 仍严格按 canonical active-slot 顺序累加；
- integer demand 保持精确整数和；
- 未 touched cell 的 persistent signal 加 0 是恒等变换；
- `persistent_substrate` 初始在 `[-1,1]`，唯一写入又总经过 clamp，因此 untouched cell 的 `clamp(x+0)=x`；
- 某个带 stale scratch 的 cell 以后重新进入 `O` 时，必须在第一次读取/累加前被明确清零。

因此全世界 scratch clear/apply 不是物理过程；真正的计算域是本步 touched cells。

静态依赖审计已经证明 `free_material_delta` 与 `detrital_delta` 在 M6 中没有任何动力学 producer/consumer，只有每步 `fill`，属于纯死状态，必须删除而不是继续优化其清零速度。`material_uptake_demand / detrital_demand / detrital_scale` 在现实现中又被后续 kernel 完整重建，因此 `reset_step_buffers()` 对它们的提前整图 fill 也是重复工作，不属于世界语义。

### E14.7 共享写入只能按两类处理：确定性归约或真实因果串行

禁止把所有 `serialize=True` 一概并行化。每个串行阶段必须先证明属于哪一类：

**A. 同一旧状态上的贡献归约。** 各 contributor 的结果不依赖同阶段更早 contributor 的提交，只是最后按 key 求和/选最大。例如 exact integer donor demand、某些已预先按 old inventory 缩放的 material-flow delta、HGT candidate argmax。此类允许改成并行 producer + deterministic segmented reduction；若是 f32，必须保持同一个 key 内原 canonical contributor 顺序和相同算术，不能用任意 atomic 顺序改变位级结果。integer 加法在已证明无溢出的表示域内可以直接使用交换律。

**B. 真实因果串行。** 更早条目的提交会改变后续条目的可用资源、资格或读到的状态。例如 junction maintenance 多条 edge 竞争同一 endpoint work、junction energy flow 中前一条 edge 的收发会改变后一条可发送 energy、construction copy 多 child 竞争同一 builder work、construction start 中早先 builder 退休会改变后续 local-template availability。此类不能仅为 GPU 并行度改写成 read-old 批处理；那会改变 M6 物理。

若要加速 A 类，项目应实现一个共用的**稳定分段归约 primitive**，而不是在每个 subsystem 单独打 atomic/排序补丁。若某阶段无法证明是 A 类，默认保留因果串行。

### E14.8 一个同步步只有两个几何时代，禁止跨因果边界复用 pair 结果

位置在 reaction 前保持不变，但 body material 会在当前动作阶段改变。因此 pair geometry 至少有两个不可合并的时代：

```text
geometry epoch 0: 步初位置 + 步初质量，供 reaction 的 contact 输入
geometry epoch 1: 同一位置 + 当前已提交质量，供当前 junction candidate / contact mechanics
```

禁止把 epoch 0 的 radius/contact 结果偷用到 epoch 1。另一方面，epoch 1 中 junction candidate 与 direct contact 都来自同一位置和同一当前质量，只是 reach predicate 不同；允许从一个覆盖两者最大 reach 的 exact superset traversal 中同时分类出两套 pair list，再分别恢复 canonical `p-major/q-ascending` 顺序。这样减少的是重复 broad-phase 工作，不是物理 pair。

空间 membership 只由位置决定，material 改变只需要 refresh radius，不需要重建 cell membership。步初 canonical cell membership 还可以同时提供 `O`，供 E14.3–E14.6 的局部场计算复用；禁止再建立彼此不一致的“生态 occupied cells”和“contact occupied cells”两套坐标规则。

### E14.9 当前实现的理论工作量与目标上界

按当前 M6 代码，忽略 pair/relationship 的数据相关成本，仅全世界派生场和 buffer 就约为：

```text
T_field_current
  = (R + 4K + 4C + 11) * W
```

其中正式 baseline `K=4, C=3, R=49`：

```text
T_field_current = 88W
                = 88 * 36,864
                = 3,244,032  grid/stencil loop-sites per step
```

reaction 的固定-capacity genome 扫描另有：

```text
T_genome_current = 4*A*LMAX
```

E14 结构完成后的因果域目标是：

```text
T_field_target
  = (C+2)*W                 # 真正全域持久场
  + R*|S|                   # exact presence samples
  + O((K+C)*U)              # local exact gradients / touched scratch

T_genome_target = 4*Lsum
```

再加真实 pair/relationship 成本。这里没有任何“性能达到多少就算对”的经验阈值；它是从数据依赖直接推出的计算域上界。

以 2026-11-01 一次仅用于量级核算、不是规则选择的运行快照 `A=1397, Lmean~=9.993, G=192` 为例：

```text
4*A*128       = 715,264   old genome-slot iterations
4*A*Lmean     ~= 55,840   actually executable-prefix iterations

88W           = 3,244,032 current dense field/stencil sites
(C+2)W        =   184,320 irreducible global-field sites before local samples
|S| <= 5A     = 6,985     in this sparse occupancy case
R*|S| <=      = 342,265   exact presence-sample stencil sites
```

这只是说明计算域错配的数量级，不允许据此改变任何生命参数、场半径、genome cap 或世界尺寸。

### E14.10 性能验收必须同一科学状态 A/B

性能结论不能比较两个已经演化到不同人口/质量/genome 分布的时刻。唯一有效的实现性能 A/B 是：

1. 从同一个 exact checkpoint 恢复完全相同的 `S_t`；
2. 使用相同 engineering allocation 与同一后端；
3. 只测 `engine.step()` 并在末端 `ti.sync()`，observer / checkpoint / status host readback 不计入 core compute；
4. 两实现都必须得到相同的科学状态转换；
5. 性能测量只负责验证后端实际收益，**不得反过来决定物理规则**。

当前 `run_m6_long.py` 的 `last_compute_seconds` 已经采用 `engine.step(); ti.sync()` 后立即计时，因此它是 core-step 口径；`recent_steps_per_second` 则包含 observer/checkpoint/status 等运行基础设施，二者不得混为一个指标。

E14 因而明确了性能根修的顺序：先消除“最大存储域代替真实因果域”的结构错误，再处理可证明的确定性归约，最后才考虑后端级 kernel fusion。禁止通过降低科学分辨率、冻结空区域的持久世界、改变同步顺序、放宽确定性或增加生态阈值来换速度。

### E14.11 步初只有一份 canonical occupied-cell index，生态与空间 broad phase 共用

E14.3–E14.6 需要 `O`，contact/junction broad phase 也需要把 carrier 映射到 world cell。二者的 cell 定义完全相同，且从步初到 movement 以前 carrier 位置不变。因此项目不得再维护两套各自重建的 occupied-cell 语义；唯一派生索引为：

```text
cell(p) = floor/clip(step-start position[p])
O       = unique { cell(p) | p in step-start active carriers }
```

这一索引在每个同步步开始构建一次，movement 后即失效，下一步重新生成。material 改变不会改变 membership，只改变 body radius；post-material geometry epoch 只 refresh radius。

为避免又退回全世界 `W` 清零/prefix，cell scratch 使用如下归纳不变量：

```text
对所有当前不在 O_prev 的 cell：
    body_presence_raw[cell] == 0
    spatial_cell_count[cell] == 0
    occupied_mark[cell] == 0
```

下一步先只遍历 `O_prev`，把这些 cell 的 raw/count/mark 清零；随后按 canonical active-slot 顺序遍历真实 carrier：

1. 计算 `cell(p)` 并写 `unit_cell[p]`；
2. 第一次命中某 cell 时把它加入 `occupied_cells`；
3. `spatial_cell_count[cell] += 1`；
4. 按原 canonical active-slot 顺序把 body mass 累积到 `body_presence_raw[cell]`。

由归纳可知，任何不在当前 `O` 的 cell 在本步 raw/count 都严格为 0，不需要整张 `W` 清零。

spatial member storage 也不需要 `cell_offset[c+1]` 形式的全世界 prefix。只对 `occupied_cells` 做：

```text
running = 0
for cell in occupied_cells:
    cell_offset[cell] = running
    running += cell_count[cell]
```

邻居 cell 的 member range 唯一读取为：

```text
[cell_offset[cell], cell_offset[cell] + cell_count[cell])
```

空 cell 满足 `cell_count=0`，因此其 stale offset 永远不会解引用。member 写入顺序可以是 GPU 工程顺序，因为所有发现的 pair 在任何世界效果提交前仍恢复 canonical `p-major/q-ascending` 顺序；pair set 与最终因果顺序不得改变。

body-presence 的 sample set `S` 同样使用“上一 sample-list 只清上一 marks”的方法生成：从 `O` 中每个 cell 加入 `{z,z±ex,z±ey}`，唯一化后得到 `S`。sample-list 的内部工程顺序不属于科学状态，因为每个 sample cell 的卷积彼此独立；每个 cell 内部的 49-point stencil 算术顺序仍必须与冻结公式一致。

这样 active carrier、occupied cell、spatial membership、局部 field sampling 形成同一个步初派生层：

```text
STRUCTURE slots
   -> canonical active_slots
   -> canonical unit_cell / occupied_cells O
      -> spatial members
      -> body-presence raw
      -> presence sample set S
      -> local gradients / touched scratch
```

这不是增加新的世界状态；它删除了多套重复索引之间潜在的不一致，并把所有局部计算统一到同一个真实几何支撑域。
