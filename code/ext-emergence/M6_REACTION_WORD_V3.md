# M6 Reaction Word v3：现实物质生态低层接口

日期：2026-11-01  
状态：理论冻结前接口草案。  
原则：沿用 M5 的单一 64-bit reaction sequence，不引入“捕食/合作/融合/分工”opcode。

---

# 1. 二进制布局保持 64 bit

仍使用两个 `uint32`：

```text
lo:
  bits  0.. 5  src_id      6 bit
  bits  6..11  dst_id      6 bit
  bits 12..21  gain        signed 10 bit, /32
  bits 22..31  bias        signed 10 bit, /64

hi:
  bits  0.. 7  src_addr    signed i8
  bits  8..15  dst_addr    signed i8
  bits 16..23  selector    u8
  bits 24..31  reserved    u8
```

保持布局不变的理由：

- M6 仍是一条连续 reaction sequence；
- genome 长度、scratch、persistent state 继续一起扩展；
- M5 的编码/复制/有限带宽框架可复用，但 M6 使用独立 codec/channel table；
- 遗传材料仍是普通 64-bit words，不出现 gene class / behavior module。

---

# 2. M6 source table

共 26 个已连接 source：`0..25`。其余 `26..63` 为未连接 no-op source，不作为 syntactically-valid insertion 的候选。

| id | source | selector/address 语义 |
|---:|---|---|
| 0 | 常数 1 | 无 |
| 1 | 自身 work energy | 无 |
| 2 | 自身总身体物质量 | 无 |
| 3 | 自身内部物质状态库存 | `selector % K` |
| 4 | 当前格外部自由物质状态库存 | `selector % K` |
| 5 | 外部自由物质状态横向梯度 | `selector % K` |
| 6 | 外部自由物质状态纵向梯度 | `selector % K` |
| 7 | 当前格 transient structure-leak energy | 无 |
| 8 | 自身横向速度 | 无 |
| 9 | 自身纵向速度 | 无 |
| 10 | 接触压力 | 无 |
| 11 | 接触表面信号总和 | 无 |
| 12 | junction/bond 信号总和 | 无 |
| 13 | 上一步 junction/bond 净 work-energy 流 | 无 |
| 14 | 上一步净物质流 | `selector % K` |
| 15 | junction/bond 机械负载总和 | 无 |
| 16 | 局部扩散信号 | `selector % C` |
| 17 | 扩散信号横向梯度 | `selector % C` |
| 18 | 扩散信号纵向梯度 | `selector % C` |
| 19 | 当前格持久 substrate | 无 |
| 20 | 内部 persistent state | `g + src_addr` |
| 21 | 单步 scratch state | `g + src_addr` |
| 22 | 自身当前界面屏障/通透状态摘要 | 无 |
| 23 | 短程 body-presence 密度 | 无 |
| 24 | body-presence 横向梯度 | 无 |
| 25 | body-presence 纵向梯度 | 无 |

说明：

- source 14 是**实际守恒物质流的上一时刻结果**，不是“被喂/被攻击”标签；
- source 14 汇总所有真实跨边界物质转移，包括 environment transport、direct contact、junction、construction allocation 与 initial seed；同一 transfer 在 donor 端记负、receiver 端记正；
- source 22 只暴露自身界面物理状态，不暴露对方 identity；
- source 23..25 来自所有现存物质结构的局部质量卷积，不暴露 PID/species/genome/phase；
- body age 继续只用于 observer，不进入程序输入；
- 不提供 species/lineage/group/component-id source。

---

# 3. M6 destination table

共 22 个已连接 destination：`0..21`。其余 `22..63` 为 no-op destination，不作为 syntactically-valid insertion 候选。

| id | destination | selector/address 语义 |
|---:|---|---|
| 0 | 单步 scratch state | `g + dst_addr` |
| 1 | persistent state | `g + dst_addr` |
| 2 | 横向主动推进请求 | 无；实际推进必须由当前 work energy 先支付 |
| 3 | 纵向主动推进请求 | 无；实际推进必须由当前 work energy 先支付 |
| 4 | 外界<->体内物质运输请求 | `selector % K`；正=吸收，负=释放 |
| 5 | 内部相邻能态转换请求 | `selector % (K-1)`；正=`Sk->Sk+1`，负=反向 |
| 6 | 扩散信号输出 | `selector % C` |
| 7 | 持久 substrate 写入 | 无 |
| 8 | 表面/连接信号 | 无 |
| 9 | junction/bond 建立倾向 | 正建立/维持，负释放 |
| 10 | junction/bond work-energy potential | 无 |
| 11 | 物质势 | `selector % K` |
| 12 | 自身界面屏障投入 | 无 |
| 13 | 主动 surface work | 无 |
| 14 | construction 构造投入 | 无 |
| 15 | 构造横向偏移 | 无 |
| 16 | 构造纵向偏移 | 无 |
| 17 | 构造身体物质分配请求 | 无；控制 builder 向 construction target 的守恒物质流 |
| 18 | hereditary template weight | 无 |
| 19 | hereditary-fragment potential | 无 |
| 20 | hereditary-fragment permeability | 无 |
| 21 | transient structure-leak-energy uptake 请求 | 无 |

禁止添加：

```text
ATTACK
EAT
HUNT
COOPERATE
MATE
FUSE
DIVIDE
SPECIALIZE
PREDATOR/PREY
```

如果观察者以后看到这些，只能由低层物质/能量/拓扑轨迹推断。

---

# 4. 关键低层方程

## 4.1 外部物质 transport

对 body `i`、状态 `k`：

```text
req_i[k] = transport_scale * action_i[k]
```

正值尝试：

```text
M_free[x,k] -> q_i[k]
```

负值尝试：

```text
q_i[k] -> M_free[x,k]
```

实际量由 donor availability、每步 transport cap 和显式 transport cost 限制。

所有同格竞争采用确定性守恒 reduction；不能因为并发请求复制物质。

## 4.2 内部化学转换

K=4，允许：

```text
S0 <-> S1
S1 <-> S2
S2 <-> S3
```

对 `Sk -> Sk+1`：

```text
q_i[k]     -= dm
q_i[k + 1] += dm
work_energy_i += dm*(epsilon_k-epsilon_{k+1}) - catalysis_loss
```

反向必须支付相同 potential difference + loss。

由顺向降势反应得到的 `work_energy` 是主动做功的统一来源。reaction 的推进输出本身只表示方向/幅度请求：实际主动推进在运动阶段先按 `movement_cost` 从当前 work reservoir 付费，不足则连续缩小。contact/junction 机械力和环境噪声是世界的被动物理，不从身体的主动 work reservoir 扣费。因此不存在 genome 凭空生成运动力。

## 4.3 body 半径

内部物质采用固定点整数 microquanta。设 `Q = sum_k q_i[k]`：

```text
mass_i = Q / MASS_SCALE
radius_i = 0                                      if Q == 0
radius_i = r0 * sqrt(mass_i / reference_mass)    if Q > 0
```

`MASS_SCALE` 是数值分辨率，不是生物语义。没有额外 `mass_floor`；1 microquantum 已经是最小正质量，因此 tiny structure 的真实半径也连续变小，禁止用几何下限给它额外接触截面。

## 4.4 接触/junction 界面

每一端有：

```text
barrier_i >= 0
surface_work_i >= 0
material_potential_i[k]
```

pair 的有效通透率必须是双方状态和主动 work 的连续函数，不允许身份判断。一个允许的形式：

```text
opening_ij = clamp(surface_work_i + surface_work_j - barrier_i - barrier_j + junction_bonus, -B, B)
P_ij = sigmoid(opening_ij)
```

物质流：

```text
J_ij[k] = clamp(km * P_ij * (mu_i[k]-mu_j[k]), -Jm_max, Jm_max)
```

两端更新严格反对称。

`surface_work` 必须从 work energy 扣费；`barrier` 的维持也有显式成本。于是：

- 一方可以投入更多 work 强迫提高通透；
- 另一方可以投入 barrier 抵抗；
- 双方同时低 barrier 可形成高通透融合样 junction；
- 没有 consent/attack 身份规则。

## 4.5 junction/bond transport

bond/junction 沿用 M5 的局部图边，但增加：

```text
work-energy flux
material flux[k]
signal coupling
hereditary fragment channel
```

物质流仍使用同一个 `material_potential`；bond 只改变 interface conductance，不另造“合作流”。

junction 建立不要求双方 `affinity > 0`。候选 pair 只看局部距离与连续表面量：

```text
attach_drive = affinity_i + affinity_j
             + surface_work_i + surface_work_j
             - barrier_i - barrier_j
```

只要净 `attach_drive > 0` 且真实 creation work 可支付即可建立；没有额外任意阈值。这样一侧的附着投入可以形成 junction，另一侧也可以用 barrier/负 affinity/运动抵抗；不存在 identity 或“双方同意”规则。

## 4.6 构造 / 生长后出芽

新结构不能从公共 free matter 自动扣固定“出生量”，也不能以零质量幽灵状态存在。construction start 必须从 builder 的真实内部库存按当前化学组成比例转移真实物质：

```text
builder q[k] -= seed_q[k]
target  q[k] += seed_q[k]
requested = clamp(build_effort,0,1) * construction_seed_cap_mass
sum_k seed_q[k] = min(requested, builder_inventory, affordable_transport) > 0
```

`construction_seed_cap_mass` 只是单步最多能搬出的量，不是最低出生质量。若连续请求量化后连 1 microquantum 都没有，或缺少真实库存/可支付搬运功，就没有新结构产生。只要第一份真实物质被切出，target 立即是普通 `STRUCTURE`；construction 是否仍在继续由独立的 builder/copy relation 表示。

随后 `DST_BUILD_MATTER_ALLOCATION` 可以继续把 builder 的内部物质守恒地输送给 target。hereditary copy 按有限带宽逐条进行，每复制一条 instruction 都支付真实 copy work；成功复制的 prefix 从下一同步步即可执行，不等待完整 genome。复制完成只关闭 construction relation，不触发任何“激活”。

construction 的多模板 heredity 按 E12 冻结。start 时只抽一次 scaffold donor，用它的 genome length 冻结本次结构 mutation 的坐标骨架；之后每个非随机 insertion 的 instruction 在真正复制时，都可按当前 builder + junction 邻居的 `hereditary template weight` 重新抽实际 donor。结构坐标先得到 `base_idx`，再按 `src_idx = base_idx mod donor_len` 读取该 donor，因此 child 可以是多个局部模板的 positional mosaic。scaffold 不会在复制途中重新决定 target length，instruction donor 也不会获得 material-source/parent 身份。

construction relation 本身是一条最大作用距离为 `construction_radius` 的临时局部通道。初始 target 已被放在该范围内；之后每次 relation 要继续 copy 或 `DST_BUILD_MATTER_ALLOCATION` 之前，都必须重新满足 builder/target 仍有真实物质载体、builder PID 未变化且环形最短距离 `d_torus <= construction_radius`。超出范围或任一端物质严格为 0 时，通道立即断开，child 已经获得的一切真实状态保留。禁止 relation 跨空间继续传物质或 hereditary information。

copy 完成、局部通道断开、builder 载体消失、target 载体消失，四者谁先发生就结束 relation。`build_matter_allocation` 因而只表示仍存在的 construction conduit 上的连续供给，不是远程亲子特权。

slot 复用按 E11 的同步边界处理：本步可供 construction 使用的 `EMPTY` slot 集合只在步初冻结。本步中途才释放的 slot 最早下一同步步才能再次承载结构。slot 只是工程存储地址，不是生命身份，也不存在同一步释放后立即换一个载体继续执行的语义。

时序按 E9 冻结：maintenance 先结算本步已经存在的结构，随后才允许当前 reaction 的 build request 切出新的 target。新 target 因而不会为“出生以前的整个步长”支付 maintenance。construction start 可以在本步末尾立即物理复制最多一个 `copy_bandwidth_instructions` 的初始 prefix，并逐 instruction 正常付费；由于本步 reaction 已经结束，该 prefix 仍然只能从下一同步步执行，所以不存在同一步 parent→child→grandchild 级联。这不是 newborn 特权，而是按真实事件时间积分。

`DST_BUILD_EFFORT` 没有额外 reproduction threshold。正请求是否产生真实 target，只由可搬出的物质、可支付做功、局部几何、有限容量与固定点数值分辨率决定。

若 builder 在 copy 完成前消失，relation 关闭；target 保留已经收到的物质、已有 work energy、已复制 hereditary prefix 和内部状态，并继续按这些真实条件运行。禁止退款、清空 target 或根据亲本状态触发死亡。

M6 运行时不区分 NASCENT/ACTIVE/INERT；槽位只表示 `EMPTY` 或有真实物质载体的 `STRUCTURE`。

## 4.7 hereditary fragment transfer

在真实 contact 或 junction 上，hereditary-specific opening 按 E13 使用双方**已付费后的非负 opening 投入之和**，而不是双端乘法许可：

```text
herit_open = clamp(max(0,perm_a) + max(0,perm_b), 0, 1)
conductance = physical_interface_permeability * herit_open
drive_ab = conductance * (potential_a - potential_b)
```

任一侧都可投入打开 hereditary subchannel；另一侧仍可通过普通 interface barrier / 机械脱离降低或切断真实界面。不存在“双方都必须开启”的 consent gate。

`abs(drive)` 不再只作为 0/1 开关。每个 receiver 的单一 HGT session 保存 `fragment_copy_credit`：

```text
remaining = fragment_target_len - fragment_progress
credit = min(remaining,
             credit + fragment_copy_bandwidth_instructions * clamp(abs(drive),0,1))
```

累计每满 `1.0` credit 才允许物理复制 1 条 instruction，同时 receiver 仍支付 `fragment_copy_cost_per_instruction`；单步不超过冻结 bandwidth。credit 最多只积到当前 fragment 尚未运输的 instruction 数，不能跨 session 储存。新 session 当步只建立、credit 从 0 开始，最早下一同步步复制。极小 drive 因而只产生极慢的信息流，不会瞬间获得满带宽。

receiver 的修改只允许：

- insertion；
- replacement；

并使用与普通复制同源的 point-copy error。

每复制 1 instruction 都收费，不能瞬时传整个 genome。

---

# 5. 语法有效随机插入

M5 的 raw 64-bit random insertion 会大量落在未连接 src/dst，使“有 insertion”不等于“新物理通道可达”。

M6 的 insertion mutation 仍生成普通 64-bit word，但生成器只保证**语法有效**：

```text
src  ~ Uniform(0..25)
dst  ~ Uniform(0..21)
gain ~ symmetric bounded nonzero distribution
bias ~ symmetric bounded distribution
src_addr/dst_addr ~ bounded signed distribution
selector/reserved ~ uniform bytes
```

这不偏好任何行为；它只不浪费 mutation 在明确未连接 opcode 上。

为了避免 syntactically-valid insertion 大量生成“数学上有效但输出严格为零”的 reaction，随机 insertion 的 gain 预注册为：

```text
sign ~ Uniform({-1,+1})
|gain| ~ Uniform({1/32, 2/32, ..., 256/32})
```

即正负完全对称、绝不取 0；bias 从 10-bit 可表示区间内关于 0 对称采样。这个规则只保证新 reaction 有非零物理耦合，不偏好任何 source/destination 或行为方向。

普通 point mutation 仍可以把有效 word 翻到未连接 id；未连接 id 保持 no-op。

---

# 6. Reachability 反推 mutation supply

M6 destination 数 `D=22`，source 数 `S=26`。

正式 neutral reachability audit 预算预注册为：

```text
N_copy = 10,000 offspring-copy events
```

要求 syntactically-valid random insertion 对每个 destination/source 都有正常供给，而不是期望远低于 1。

若每 offspring 的 valid-insertion 概率为 `p_ins`，则 destination 的平均出现次数：

```text
lambda_dst = N_copy * p_ins / D
```

source：

```text
lambda_src = N_copy * p_ins / S
```

取：

```text
p_ins = 0.025
```

得到：

```text
lambda_dst = 10000*0.025/22 = 11.36
lambda_src = 10000*0.025/26 = 9.62
```

若近似 Poisson，某一个 destination 在整个 10k copy 中一次都没出现的概率：

```text
P0_dst ~= exp(-11.36) = 1.16e-5
```

22 个 destination 的 union bound：

```text
P(any destination absent) <= 22*1.16e-5 ~= 2.6e-4
```

因此 `p_ins=0.025` 不是按“哪个行为好看”调出来的，而是按**低层接口覆盖概率**反推。

source 的零出现概率近似：

```text
P0_src ~= exp(-9.62) = 6.65e-5
P(any of 26 sources absent) <= 26*6.65e-5 ~= 1.73e-3
```

即 source 覆盖也高于约 99.8%。正式 neutral test 仍以实际 deterministic mutation stream 统计为准，不用近似概率代替验收。

但“source 集合和 destination 集合分别出现过”仍不足以证明任意 `source -> destination` 组合可达。`26*22=572` 个 pair 若只依靠 rare insertion，在 10k offspring 内不可能全部得到良好采样。因此 M6 增加一个**codec-field mutation**，它仍然是普通无偏突变，不是行为模块：

```text
channel_remap_rate = 0.010 / copied instruction

发生时：
  50%: src_id <- Uniform(valid source ids except current)
  50%: dst_id <- Uniform(valid destination ids except current)
```

它只改变 64-bit reaction 中已经存在的 `src_id` 或 `dst_id` 字段；gain、bias、selector、地址和另一端通道保持不变。

因此 connected reaction graph 满足：

```text
(s,d) -> (s',d) -> (s',d')
```

任意合法 pair 之间的 channel-field mutation graph diameter <= 2。换句话说，不需要等待恰好翻中某个 raw bit pattern，任意低层感知都能在一步 channel remap 后接到现有动作，任意动作也能在一步 remap 后接到现有感知；任意完整新 pair 最多两步。

按 neutral audit 的保守最小平均 genome 长度 `L=8` 计算，10,000 offspring 至少复制约 80,000 instructions：

```text
expected channel remaps = 80000*0.010 = 800
expected source remaps  = 400
expected dst remaps     = 400

lambda_source_target ~= 400/26 = 15.38
lambda_dst_target    ~= 400/22 = 18.18
```

近似 Poisson：

```text
P(any source target never sampled) <= 26*exp(-15.38) ~= 5.4e-6
P(any dst target never sampled)    <= 22*exp(-18.18) ~= 2.8e-7
```

这解决的是**编码地形可达性**，不是提高某种生态策略的奖励。正式 neutral test 必须验证实际 deterministic mutation stream 的字段覆盖和 graph-distance 性质。

结构 mutation 第一版预注册：

```text
valid insertion        0.025 / offspring
deletion               0.035 / offspring
segment duplication    0.004 / offspring
point-copy error        0.002 / copied instruction
channel field remap     0.010 / copied instruction
```

segment duplication 长度限制为 1..4 instruction，均匀取值，条件允许时平均增加 2.5 instruction，因此中等长度 genome 的无选择一阶长度漂移近似：

```text
+0.025*1 - 0.035*1 + 0.004*2.5
= 0
```

所以结构 mutation 不预设 genome 应该越来越长或越来越短。

边界处（长度 1、工程上限）事件可能被阻止；必须单独累计 capacity/blocked counters，不得偷偷改成另一类 mutation。

---

# 7. M5 可达性失败的定量对照

M5 ancestor 长度 6，point-copy error `p=0.002`。

其中 `build_effort dst=10` 到 `bond_affinity dst=8` 在 6-bit destination 中只差一个 bit。一次复制该 instruction 恰好产生这个变化的概率约：

```text
0.002 * (1/64) = 3.125e-5
```

若一个 screen 世界约产生 2,000~2,400 descendants，则该特定一步变化期望只有：

```text
0.0625 ~ 0.075
```

M5 insertion `0.001 / offspring`，raw destination 64 种均匀，随机插入直接落到 `dst=8` 的期望（2000 offspring）只有：

```text
2000 * 0.001 / 64 = 0.03125
```

即使还没考虑 gain 正负、source 是否有用、双方要在空间中相遇并同时表达正 affinity，单世界得到可工作的 bond 起点的期望已经远低于 1。

因此 M5 Phase A 里 bond 长期为 0 与编码概率一致，不能解释成“生命不想合作”。

---

# 8. 初始 standing variation

M6 初始种群不再是 1200 个逐 bit 完全相同 clone。

先定义一个只保证基本物质摄取/化学供能/运动/自体构造的 minimal viable core；每个初始 body 从该 core 经过固定次数的**同一正式 mutation operator**生成。

预注册：

```text
standing_variation_copy_rounds = 4
```

这不是给任何生态策略模板；它只是让 t=0 具有由正式 mutation law 自然产生的站立变异。

禁止在祖先中手工加入：

- bond affinity；
- surface predation；
- fusion junction；
- hereditary transfer；
- division-of-labor pathway。

若这些在初始 variation 中随机出现，也必须来自同一 mutation operator，不能人为挑选保留。

---

# 9. v3 冻结前必须通过的纯理论检查

1. 22 个 destination 是否全部是低层物理量，而非行为答案；
2. 所有 material/energy 更新是否可写进同一守恒账本；
3. 外部环境泵是否是唯一持续自由能注入之一，且与生命身份无关；
4. build 是否能从单 body 自身物质完成，不依赖公共 free matter“凭空长孩子”；
5. predation-like drain 是否只来自 pairwise material flux，不存在 kill reward；
6. fusion-like 状态是否只来自连续 interface permeability/junction，不存在 merge/mate opcode；
7. HGT 是否按有限带宽复制普通 instructions，不挑“有益片段”；
8. mutation rates 是否由接口覆盖/长度漂移反推，而非看实验结果调参；
9. standing variation 是否由正式 mutation operator 生成；
10. observer 的“捕食/合作/融合”等标签是否完全不回写动力学。
