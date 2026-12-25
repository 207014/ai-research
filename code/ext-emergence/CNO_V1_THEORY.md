# CNO v1 冻结理论：计算的物理化、组织熵与跨时间数字生命

日期：2026-11-01
状态：**实现前理论冻结。**

CNO = Computer-Native Organism。CNO v1 不是 M6 的 feature patch，也不继承 M6Engine。M6 冻结为守恒物质生态基线；CNO 只复用经过证明、且物理语义完全不变的低层数学规律或工程设施。

---

# 0. 目标与禁止项

CNO v1 的目标不是把“智能动作”写进引擎，而是建立这样一个数字世界：

> 物质、自由能、低熵组织、计算时间、记忆、遗传复制、身体损伤与环境时间结构全部具有真实代价，使跨时间计算策略能够通过生存与复制的物理后果被选择。

引擎禁止出现高层语义 primitive：

```text
HUNT / ATTACK / COOPERATE / PLAN / PREDICT / LANGUAGE / MATE / SPECIALIZE
species / team / reward / fitness bonus
```

引擎只允许低层局部过程：物质运输、化学转换、推进、局部信号、低熵组织修复、有限计算、有限记忆、有限带宽遗传复制、局部分裂。

不存在“一个 organism 获得 N cycles”的对象。**计算能力属于每个物质结构本身。** 多结构系统只能通过真实空间、扩散信号与有能量代价的局部 junction 形成更大的计算组织；引擎不预先定义 organism/network 边界。

---

# 1. 唯一运行时 occupancy

运行时只有：

```text
EMPTY     <=> Q_i = 0
STRUCTURE <=> Q_i > 0
```

其中

```text
Q_i = sum_k q_i[k]
```

`alive/dead/corpse/nascent/active/inert` 全部不是 phase。

结构是否具有控制能力由低熵组织量 `O_i` 决定：

```text
0 <= O_i <= Q_i
```

因此：

```text
Q_i > 0, O_i > 0  : 有物质且仍有计算/控制能力
Q_i > 0, O_i = 0  : 无控制的尸体/残骸
Q_i = 0           : EMPTY
```

“尸体”是观察者对物理状态的描述，不是引擎权限标签。

---

# 2. 守恒物质与化学自由能

沿用四级等质量物质：

```text
S0 <-> S1 <-> S2 <-> S3
epsilon0 > epsilon1 > epsilon2 > epsilon3
```

所有物质数量使用整数 microquanta。

配置边界必须保证一个初始 `STRUCTURE` 至少含 1 个 material microquantum；`init_body_mass>0` 但量化为 0 的配置不是近似，而是非法状态。由于合法动力学允许守恒物质集中到单一 body channel 或单一环境 cell，世界总 material microquanta 必须落在单个 signed-i32 inventory 的精确域内；否则所谓“整数严格守恒”在状态空间上并不成立，配置应在世界创建前直接拒绝。

所有跨 Python -> Taichi kernel 边界的离散坐标、allocation 尺寸、loop bound 与精确 scale 必须在创建世界前证明可表示为它们真实使用的 signed-i32；RNG seed 必须落在 signed-i32 seed 域。所有进入 f32 物理 kernel 的连续参数不仅要求 Python `finite`，还必须落在有限 f32 可表示范围。禁止依赖后端隐式截断、整数回绕或 `float64 -> float32 = Inf`；这些不是数值误差，而是非法世界定义。

环境共享 uptake 的 `demand` 不是守恒库存，而是同一 cell/state 上所有结构的同步请求和，因此使用 signed-i64 累加；真实 `free_material/body material` 仍使用 signed-i32。所有先量化为单个 i32 request 的 per-step mass cap 必须在配置边界落入 signed-i32。结合 `STRUCTURE=>Q>=1` 与 `M_total_micro<=INT32_MAX`，有 `active_count<=INT32_MAX`，故单 cell/state 的最坏同步 demand 上界小于 `INT32_MAX^2 < INT64_MAX`，比例结算在定义域内不会整数溢出。

世界物质总量：

```text
M_total = sum_x,k M_free[x,k] + sum_i,k q_i[k]
```

除 checkpoint 损坏外，任何同步步都必须严格满足：

```text
Delta M_total = 0
```

同体 downhill conversion：

```text
Sa -> Sb, epsilon_a > epsilon_b
work_gain = dm*(epsilon_a-epsilon_b) - loss
```

uphill conversion：

```text
Sb -> Sa
work_cost = dm*(epsilon_a-epsilon_b) + loss
```

化学损失进入显式热/耗散账本；不得产生隐藏 reward。

同一步同时存在多个 conversion request 时，先用旧物质库存确定所有候选通量，再计算每条通量的净 work 变化。所有净产 work 的通量完整保留；所有净耗 work 的通量共享：

```text
E_available = E_work_old + sum(positive work gains)
```

若总净耗超过 `E_available`，所有净耗通量按同一比例缩小并向下量化。这样同一步化学释放可以真实支付同一步化学耗能，但结果不依赖 instruction/channel 的提交顺序。

---

# 3. 低熵组织 O 是身体秩序，不是第二种物质

`O_i` 表示 body material 中仍保持可工作的低熵组织的 microquanta 数；它不是额外物质，因此：

```text
0 <= O_i <= Q_i
```

每单位组织具有额外可存储自由能：

```text
E_order_i = (O_i / material_scale) * epsilon_order
```

完整可存储能量包含：

```text
E_stored = chemical_energy
         + sum_i work_energy_i
         + sum_i E_order_i
         + thermal_field_energy
```

## 3.1 被动组织退化

每个同步步，组织按连续率退化。固定点实现使用 fractional credit，禁止“小结构永不衰减”的 floor 阈值：

```text
decay_credit_i += O_i * r_order_decay
dO = floor(decay_credit_i)
decay_credit_i -= dO
O_i -= dO
```

失去的组织自由能：

```text
(O_old-O_new)/scale * epsilon_order
```

转入局部热场，不凭空消失。

`order_decay_credit` 是承载在现有 `O` 上的广延分数状态，不是 carrier 的免费时钟。任何**非被动退化本身**造成的 `O_old -> O_new < O_old` 都必须同步：

```text
order_decay_credit *= O_new / O_old
```

`O_new=0` 时 credit 清零。主动修复新增的 O 从零 decay-credit 开始，因此修复使 O 增大时原 credit 不放大。

## 3.2 主动修复

程序只能提出 `repair_request`。真实修复量满足：

```text
dO <= Q_i - O_i
work_cost = dO/scale * (epsilon_order + repair_loss)
```

实际增加的组织能：

```text
dE_order = dO/scale * epsilon_order
```

`repair_loss` 转入局部热。

work 不足时，修复量按可支付量连续缩小；不存在 viability threshold。

无序物质 `U=Q-O` 的 `decompose_credit` 同样是广延分数状态。修复会把一部分 U 变为 O，因此：

```text
decompose_credit *= U_new / U_old
```

新由 order decay 产生的 U 从零 decomposition-credit 开始；被动 decomposition 自身只扣除其整数事件并保留不足 1 microquantum 的余数。任何其他过程若让 U 归零，decompose credit 同时清零。

## 3.3 `O <= Q` 必须在所有物质边界闭合

`O` 是现有 body matter 的组织属性，因此任何主动 body-material 外流完成后都必须满足：

```text
Q' = sum_k q'[k]
O' = min(O, Q')
```

被迫失去的组织量：

```text
dO_forced = O - O'
```

其组织自由能全部转入局部热：

```text
heat += dO_forced/scale * epsilon_order
```

这不是额外死亡规则，而是 `O` 不能脱离其承载物质独立存在的直接结果。

同一物质外流还必须把 `order_decay_credit` 按 `O'/O`、`decompose_credit` 按 `U'/U` 缩到仍由 carrier 承载的部分；被移出 body 的物质不允许把其分数熵时钟留给幸存结构。

分裂不使用上述“破坏组织”路径，而是把 parent 的 `material/order/work` 按同一个实际 child mass fraction 分割，因此 parent/child 两边天然继续满足 `O<=Q`，也不会凭空制造或销毁组织自由能。

---

# 4. 尸体与分解从同一 O 定律推出

结构中无序物质量：

```text
U_i = Q_i - O_i
```

只有无序部分发生被动分解：

```text
decompose_credit_i += U_i * r_decompose
dQ = min(U_i, floor(decompose_credit_i))
```

释放的 body material 按原 body 状态占比分配，再进入环境最低势 `S3`：

```text
q_i[k] -= release_k
M_free[x,S3] += sum_k release_k
```

从 `Sk` 降到 `S3` 的化学势差进入局部热：

```text
heat += release_k/scale * (epsilon_k - epsilon3)
```

所以尸体不会瞬间消失，也不会瞬间变成高势资源。

当 `O_i=0` 时，结构没有计算能力，`U_i=Q_i`，只能继续被动分解。其他结构必须通过真实局部运输摄取其分解产物。

当 `Q_i` 最终到 0：

```text
phase_i = EMPTY
remaining work_energy_i -> local heat
O_i = 0
```

没有 kill reward，没有 death bonus。

---

# 5. 计算吞吐由 O 产生，计算本身占用真实时间

每个结构保存：

```text
pc_i                 当前 microcode 指令位置
cycle_fraction_i     小于 1 的分数执行信用
```

每步可产生的物理计算机会：

```text
cycle_budget_real = cycle_fraction_i
                  + k_compute * (O_i/material_scale)

cycles_i = floor(cycle_budget_real)
cycle_fraction_i = cycle_budget_real - cycles_i
```

`cycle_fraction` 只保存不足 1 个 instruction 的分数，不保存未使用的整数 cycles。未使用的本步硬件时间不会跨步囤积成未来 burst。

只要 `O_i=0`：

```text
cycles_i = 0
```

因此尸体无须额外 `disable_controller`。

microcode 不是每个 world step 从 0 免费重跑完整 genome。每完成一条指令：

```text
pc_i = (pc_i + 1) mod genome_len_i
```

下一物理步从保存的 `pc_i` 继续。

复杂程序因此具有真实 latency：在相同 `O` 下，完整扫过 L 条指令需要约

```text
T_scan ~ L / (k_compute * O_mass)
```

更长程序不是“GPU 多算一点但生物无感觉”，而是生物自身反应更慢。

---

# 6. 每条计算都支付 work，不存在免费 CPU

每个执行 instruction 支付：

```text
E_instr = E_base
        + E_sensor_read(source_class)
        + E_memory_access(source/destination class)
```

work 不足以支付下一条 instruction 时，本步停止执行；该条 instruction 不产生任何部分效果。

支付的计算 work 全部进入本地热场：

```text
work_energy_i -= E_instr
thermal[x_i] += E_instr
```

因此：

```text
复杂计算更慢
复杂计算更耗能
高 O 能提高吞吐，但 O 自身持续退化，需要修复
```

这三项同时成立。

---

# 7. CNO microcode：连续、可突变、无高层语义

CNO v1 使用 64-bit instruction word，仍采用两个 u32 存储，保持 bit mutation 的局部性。

每条 word 具有：

```text
source id
source relative address
destination id
destination relative address
gain
bias
selector
predicate mode
```

核心计算：

```text
z = source + bias
predicate = P(z)
delta = gain * tanh(z)
```

predicate modes 只允许低层门控：

```text
ALWAYS
z > 0
z < 0
abs(z) > 1
```

门控 false 时仍消耗 instruction 的基本 decode 时间与实际 source read cost，但不执行 destination write，也不支付并未发生的 memory-write cost。实现可以为判断 predicate 先求 source 数值，但整条 instruction 的物理提交是原子的：先由 `predicate` 决定本条真实 access 集，再计算总 cost；若当前 work 不足，则不扣 work、不产生 destination effect、`pc` 不前进。

禁止任意 `JUMP` 和无界 `LOOP`。循环来自 `pc` 对 genome 的循环扫描以及跨物理时间的 persistent state；所以“思考循环”占用真实世界时间。

## 7.1 sources

最小 sources：

```text
CONST_ONE
OWN_WORK
OWN_MASS
OWN_ORDER_FRACTION
OWN_VX / OWN_VY
LOCAL_FREE_MATERIAL
FREE_MATERIAL_GX / GY
LOCAL_SIGNAL
SIGNAL_GX / GY
LOCAL_HEAT
JUNCTION_SIGNAL
JUNCTION_STRENGTH_SUM
WORK_REGISTER_REL
LONG_MEMORY_REL
```

## 7.2 destinations

最小 destinations：

```text
WORK_REGISTER_REL
LONG_MEMORY_REL
REQUEST_MOVE_X / Y
REQUEST_TRANSPORT
REQUEST_CONVERSION
REQUEST_SIGNAL
REQUEST_REPAIR_ORDER
REQUEST_REPRODUCE
REQUEST_REPRO_OFFSET_X / Y
REQUEST_CHILD_MASS_FRACTION
REQUEST_JUNCTION_SIGNAL
REQUEST_JUNCTION_AFFINITY
```

不存在 `PLAN/PREDICT/HUNT/COOPERATE`。

---

# 8. 工作记忆与长期记忆是物理时间中的状态

## 8.0 `O` 是有限数字硬件基底，不只是“算力系数”

`O_i` 表示仍保持低熵组织的 body matter，因此所有可长期保存、可继续复制、可作为局部接口锚点的数字结构都必须有由 `O_i` 推出的有限物理容量。CNO v1 冻结两种精确整数密度：

```text
k_H = hereditary_slots_per_order_mass          # 每单位 O mass 的遗传存储 instruction slots
k_J = junction_anchor_strength_per_order_mass # 每单位 O mass 可锚定多少个 full-strength J_max
```

遗传存储容量：

```text
H_i = floor(O_i * k_H / material_scale)
```

其中一个 genome instruction 占 1 个 hereditary slot；reproduction buffer 中**已经真实复制完成**的每个 instruction 也占 1 个 slot。因此任何 accepted state 必须满足：

```text
genome_len_i + repro_progress_i <= H_i
```

尚未写入的 `repro_target_len-repro_progress` 不占存储；少量固定 reproduction metadata、`pc/cycle_fraction` 等属于固定控制硬件，不随信息规模增长。

junction endpoint 的锚定容量使用 junction-order microquanta 表示：

```text
A_i = floor(
    O_i * k_J * junction_order_scale / material_scale
)

sum_{e incident to i} J_e <= A_i
```

这不是从 `O` 再扣一份能量；`O` 是提供固定硬件密度的 body substrate，而 junction 自身的低熵自由能仍由独立的 `E_junction` 账本支付。类似地，同一块有序硬件可以同时拥有指令存储密度、working-memory 密度和接口锚定密度；这些密度是硬件结构常数，不是可重复领取的能量奖励。

由于：

```text
sum_i O_i <= M_total_micro
J_e >= 1 for every alive edge
```

世界中可物理存在的最大 genome 长度与 alive junction 数都有由守恒物质推出的有限上界：

```text
L_i <= floor(M_total_micro * k_H / material_scale)

#alive_edges
    <= floor(sum_i A_i / 2)
    <= floor(M_total_micro * k_J * junction_order_scale
             / (2*material_scale))
```

因此 `genome_max_instructions` 和 `max_junctions` 才能严格只是可扩展工程 allocation，而不是隐藏的生物学上限。

每个 structure 具有由当前 `O` 决定数量的 working registers `R_i[r]`，以及与 genome instruction slot 对齐、同样受 O 容量约束的 long memory `M_i[g]`。数组 allocation 只负责承载这些真实槽位，不定义其数量。

两类模拟记忆值都严格限制在归一化区间：

```text
-1 <= R_i[r] <= 1
-1 <= M_i[g] <= 1
```

因此“记忆容量”只能来自真实槽位数量和刷新带宽，不能借助一个无界浮点数的指数范围获得无限状态容量。

可访问槽位数只由真实 `O` 决定：

```text
R_phys   = floor(k_work_mem * O_mass)
R_access = R_phys
M_access = min(genome_len, floor(k_long_mem * O_mass))
```

`R_alloc` 只是 GPU storage allocation，**绝不能进入科学容量公式**。任何 accepted state 必须满足 `R_alloc >= max_i R_phys_i`；若 step-start 已不能表示当前 O 对应的 working-memory 硬件，或本步 repair 使某 structure 的 `R_phys` 首次超过当前 allocation，则该 candidate transition 因 engineering censorship 被拒绝，扩展 `R_alloc` 后从最近 exact checkpoint 重放。新增 allocation 槽初始化为 0，因此单纯扩 R 不得改变 scientific state/digest。

`genome_len` 是长期记忆地址空间上限。每步在任何 microcode 执行前，超出当前 `R_access/M_access` 的状态被清为 0；而且任何**步内物理边界**只要使 `O` 降低，就必须在该边界立即重新计算 `R_access/M_access` 并清除新容量之外的 working/long-memory 状态，不能把已经失去硬件载体的信息带到本步后续因果或 checkpoint。任何 accepted state/checkpoint 因此都必须在当前 O 容量之外为 0。之后修复组织也不会让旧信息凭空恢复；新增组织只增加未来可用的空槽。

relative working-memory address 对 `R_access` 取模；`R_access=0` 时读取为 0、写入无效。long-memory 地址同时必须落在 `[0,M_access)`。所以极小结构即使遗传了很长 genome，也不拥有与大型有序结构相同的记忆硬件。

working register 每步被动泄漏：

```text
R(t+1) = retention_work * R(t)
```

long memory 泄漏更慢：

```text
M(t+1) = retention_long * M(t)
```

读写都占 instruction；long-memory 写额外支付 memory-write work。

所以保持一段信息需要程序反复刷新它，真实消耗 cycles 和 work。引擎不提供“永久免费 bit”。

learned memory 不遗传给 child；child memory/registers 初始化为 0。遗传的是产生学习过程的 microcode，而不是父代经历。

---

# 8A. 持久局部 junction：有组织能、有寿命、有带宽，不伪造弹簧力学

CNO v1 允许两个局部相邻的 `STRUCTURE` 之间存在 persistent junction。它不是 organism 身份、亲缘标签或神经网络层，而是一个低层物理接口。

每条 junction 保存：

```text
endpoint slot + endpoint PID
J_e                  interface-order microquanta
junction_decay_credit
```

其中：

```text
0 < J_e <= J_max
E_junction = J_e / junction_order_scale * epsilon_junction
```

所以 junction 不是免费布尔边；它本身属于低熵组织能 reservoir。

## 8A.1 几何与身份

结构 body radius 只由真实 body mass 决定：

```text
r_i = r0 * sqrt(Q_i / reference_mass)
```

junction 只有在：

```text
d_torus(i,j) <= junction_radius_factor * (r_i+r_j)
```

时才有效。

edge 同时保存 endpoint PID，因此 EMPTY slot 后续被新 carrier 复用时，旧 edge 不会错误绑定到新生命。

若 endpoint 变 EMPTY、PID 不匹配或几何距离超过局部接口范围，junction 当步失效；其剩余 `E_junction` 全部转为 local thermal，不返回 work。

Junction **不施加 spring force**，也不储存 elastic energy；因此 CNO v1 不伪造尚未闭合的弹性力学。它是局部、耗散型、持久的信息接口，而不是免费机械绳索。

## 8A.2 Junction 被动失序

每步：

```text
credit_e += J_e * r_junction_decay
dJ = floor(credit_e)
credit_e -= dJ
J_e -= dJ
heat += dJ / scale_j * epsilon_junction
```

`J_e=0` 时 edge 消失。

在几何/PID 验证和被动失序之后，若某 endpoint 因 body `O` 降低而出现：

```text
S_i = sum_incident J_e > A_i
```

所有 incident edge 必须基于**同一收缩前快照**同步按比例收缩。对 edge `e=(i,j)`：

```text
f_i = min(1, A_i/S_i)
f_j = min(1, A_j/S_j)
J'_e = floor(J_e * min(f_i,f_j))
```

所以对任一 endpoint：

```text
sum_incident J'_e <= A_i
```

整数 floor 留下的锚定容量可以为空，不反向“补发”到某条 edge；这避免 edge-slot 顺序成为科学因素。被迫失去的 `J_e-J'_e` 的 junction-order 能全部转热；`junction_decay_credit` 作为 `J` 上的广延分数状态按 `J'/J` 同比例缩放。`J'=0` 时 edge 消失。

## 8A.3 Junction 生长只来自端点真实 work

microcode 只有一个低层标量输出：

```text
REQUEST_JUNCTION_AFFINITY
```

每个 structure 每个同步步最多把 junction-growth work 投向**一个**当前局部近邻，避免 slot-order 抢预算。目标规则冻结为：

1. 在 junction 几何半径内搜索所有其他 step-start STRUCTURE；
2. 选择 torus 距离最近者；
3. 完全相等时按 stable PID 排序；
4. slot 号不作为传感输入，也不决定科学选择。

因此“选谁连接”没有 partner/species/mate primitive；程序只能通过自身移动改变谁成为真实近邻。

正 affinity 先产生 endpoint-local growth proposal；这个阶段只读取当前 work，不修改 junction 或能量：

```text
requested_dJ = floor(tanh(max(0,affinity)) * junction_growth_cap_micro)
unit_cost = (epsilon_junction + junction_growth_loss) / junction_order_scale
actual_dJ <= affordable work
```

随后按 unordered endpoint-PID pair 一次性结算。若只有一端选择该 pair，就只有这一端出资；若两端同步选择彼此，则两端 proposal 同时进入同一个 pair settlement。设现有接口剩余容量为 `R_J`：

```text
P = proposal_a + proposal_b

P <= R_J:
    alloc_a = proposal_a
    alloc_b = proposal_b

P > R_J:
    alloc_a ~= proposal_a/P * R_J
    alloc_b ~= proposal_b/P * R_J
```

整数 microquanta 先取 floor，剩余 1 个量子按最大 fractional remainder 分配；fractional remainder 完全相等时才用稳定 PID 作为 deterministic tie-break。**active slot 顺序和 edge storage slot 不参与谁付款、谁获得剩余容量。**

实际支付：

```text
work -= actual_dJ * unit_cost
E_junction += actual_dJ/scale_j * epsilon_junction
heat += actual_dJ/scale_j * junction_growth_loss
```

若 pair 已有 junction，则增长同一 edge；若没有且 pair allocation 总量大于 0，建立新 edge。两个 endpoint 同步选择彼此时，两份真实付款按上述同步比例结算，总量不能超过 `J_max`。

pair 自身的 `J_max` 约束之后，还必须同时满足 endpoint anchor capacity。先对全部 canonical candidate pair 计算 pair-level `requested_growth`，再对每个 endpoint 汇总：

```text
D_i = sum_candidate_pairs_incident_to_i requested_growth
R_i = max(0, A_i - current_incident_J_i)
```

每个 candidate pair `e=(i,j)` 的最终总增长：

```text
alloc_e = min(
    requested_growth_e,
    floor(requested_growth_e * R_i / D_i)  if D_i>R_i,
    floor(requested_growth_e * R_j / D_j)  if D_j>R_j
)
```

全部 `D/R` 都来自 growth commit 之前的同一个快照，因此即使一个 endpoint 同时收到多个单向 proposal，也不会由 commit/edge-slot 顺序抢锚定容量。随后 `alloc_e` 再按该 pair 两端真实 proposal 比例分摊付款；mutual exact tie 仍只用 stable PID 作为最后一量子 tie-break。

## 8A.4 Junction 信息带宽与 fan-out 成本

每个 structure 另有低层输出：

```text
REQUEST_JUNCTION_SIGNAL[channel]
```

结构在 step t 实际发出的 junction surface message 为归一化有限向量。定义：

```text
conductance_i = sum_{edge incident to i} J_e / J_max
raw_message_c = tanh(request_c) * junction_signal_scale
cost_i = junction_signal_cost_per_unit
       * conductance_i
       * sum_c abs(raw_message_c)
```

work 不足时所有 channel 同比例缩小；支付 work 全部转 local thermal。

实际 surface message 在 step t 末保存。step t+1 microcode 才能读取：

```text
JUNCTION_SIGNAL[c]_i
    = sum_edges strength_e * surface_message[c]_neighbor

JUNCTION_STRENGTH_SUM_i
    = sum_edges strength_e
```

其中 `strength_e = J_e/J_max`。

若结构在 message commit 时没有任何实际 junction conductance，则不存在承载该消息的物理接口，`junction_surface_message` 必须为零；不能把“尚未连线时的待发送值”作为免费持久内部状态保存到未来。

因此：

- junction 有一整步真实通信 latency；
- 一条边每步只传固定 channel 数的有限 f32 向量；
- fan-out 越大，发送同样幅值越贵；
- 没有“免费广播到整个网络”。

---

# 9. 分裂与遗传：先复制信息，再真实分物质

CNO v1 不创建 NASCENT phase。

每个结构内部只有一个 reproduction-copy buffer：

```text
repro_progress
repro_target_len
repro_buffer
repro_start_step
structural_mutation_plan
```

程序提出 reproduction request 后，父结构用有限带宽逐 instruction 复制 genome 到 buffer，每条 copy 支付 work；突变在 copy 时发生并写入 buffer。

每复制一条 instruction 前都必须还有真实 hereditary substrate：

```text
genome_len + repro_progress + 1 <= H_parent
```

不足时复制只是物理停滞，不是 engineering censorship，也不扣 work。修复/增长 O 后可以继续。

copy 完成前没有 child，所以不存在“未复制完却要求完整控制能力”的伪状态。

copy 完成后，在一个真实 EMPTY slot 上发生局部分裂：

```text
parent material -> child material
parent organization -> child organization
parent work -> child work
```

三者都按同一个实际 child mass fraction 分割，禁止赠送 child energy/order。

真正创建 child 之前还必须由 split 后的真实 O 证明两份遗传带都有载体：

```text
genome_len_parent <= H_parent_after_split
repro_target_len  <= H_child_after_split
```

不满足时分裂不发生，完成的 copy buffer 保持在 parent 上等待未来物理条件变化；这不是 minimum viable mass 常数，而是“信息必须有物理存储”的直接结果。只有物理上已经要求创建 child 但当前 `N` allocation 不够时，才属于 engineering capacity rejection。

child position 由低层 offset request 决定并限制在局部分裂半径内。

child genome 来自完成的 copy buffer；child learned memory/registers 清零；`pc=0`。

分裂不会重置已经积累的熵增时间。`order_decay_credit` 按 parent/child 实际 `O` 分割，`decompose_credit` 按 parent/child 实际无序物质 `U=Q-O` 分割；两边 credit 之和保持不变。若对应 carrier 总量为 0，相关 credit 为 0。

new child 不进入当前步冻结的 active list，下一同步步才开始计算和被动退化。

不存在 minimum viable child mass；唯一离散下限是一个 material microquantum。

## 9.1 O 损伤如何破坏遗传信息

任何会降低 `O` 的物理边界之后都立即重新计算 `H_i`，不能等到下一步让已经失去载体的信息继续参与本步后续因果：

1. 若 `H_i < genome_len_i`，线性 genome tape 的高地址 suffix 被真实销毁到 `H_i`；对应 long-memory state 清零，`pc` 重新落入新 executable prefix。源 genotype 已改变，所以任何开放 reproduction-copy session 整体取消，已复制 buffer 清零。
2. 若 genome 仍完整但 `H_i < genome_len_i + repro_progress_i`，只把 buffer progress 缩到 `H_i-genome_len_i`，被挤出的 buffer suffix 清零；源 genotype 未变，session metadata 保留，未来可重新复制尾部。
3. O 随后被修复只提供新的**空** hereditary slots；被毁信息不会复活。

因此主动排出有序 body matter、被动 organization decay、分裂都不能把超出剩余硬件容量的 genome/buffer 信息免费带到未来。

---

# 10. genome 长度必须可进化，但 structural mutation 一次只做一个局部事件

每次 reproduction 开始冻结一个 structural mutation plan：

```text
NONE
INSERT one instruction
DELETE one instruction
DUPLICATE one instruction
```

只允许一次局部结构事件，避免一次 reproduction 把 genotype 映射完全打碎。

instruction point mutation 只做局部字段改变：

```text
source remap
 destination remap
 gain +/- one quantization unit
 bias +/- one quantization unit
 predicate remap
```

insert 的新 instruction 从所有已连接低层 source/destination/predicate 中无偏生成。

因此 genome 能增长，也保持有限突变距离。

## 10.1 复制保真度必须可进化，mutation 不能是生命无法改变的外部雨噪声

固定的 per-instruction mutation rate 会让 genome 越长，整条复制至少出现一个错误的概率越高；若生命不能通过真实代价提高复制保真度，那么复制器本身永远不能进化，复杂遗传程序会遇到由引擎强加的错误负荷墙。CNO 不允许用“把 mutation rate 调低”来掩盖这个问题。

mutation 的基础强度仍是世界材料/复制介质的噪声常数，但**本次复制的实际 hazard 必须由生命投入的复制 work 决定**。不新增高层“EVOLVE/ERROR_CORRECT” opcode；复用已有低层 `REQUEST_REPRODUCE` 幅度。一次新的 reproduction-copy session 开始时冻结：

```text
F = min(32, floor(max(0, REQUEST_REPRODUCE)))
```

`F` 是本次复制的数字纠错深度，属于固定大小的 reproduction metadata；copy session 结束、取消或 parent 被清空时归零。已经开始的 session 不因之后 request 波动而改变 F。

所有基础 mutation probability `p_j` 先映射到完整 u32 counter-RNG 事件格：

```text
U   = 2^32
T_j = floor(p_j * U)       # 0 <= T_j <= U
```

本次复制的实际整数 hazard：

```text
T_j(F) = 0                                  if T_j = 0
         max(1, floor(T_j / 2^F))           otherwise

mutation_event <=> hash_u32(seed, session_start_step, parent_pid, channel) < T_j(F)
```

所以每增加一级 F，所有 point/structural copy-error hazard 减半。只要基础 hazard 非零，有限 F 永远不会把它变成 0；`F=32` 后达到显式的数字随机格下限 `1/2^32`。这不是隐藏阈值：CNO 的 genome/allocation 坐标本身也限制在 signed-i32 域，u32 hazard 格是世界定义的一部分。

结构 mutation 的 `INSERT/DELETE/DUPLICATE` 三个基础 hazard 分别按同一 F 缩放，再使用一个 canonical u32 draw 按累计整数区间选择；point mutation 的 source/destination/gain/bias/predicate 各自使用独立 counter-RNG channel。slot 顺序和 GPU allocation 不参与随机事件。

更高保真度必须逐 instruction 支付额外 work：

```text
E_copy_word(F) = E_copy_base + F * E_fidelity_level
```

work 不足时该 instruction 不复制、不突变、不推进 `repro_progress`。因此保持更长、更可靠的 genome 需要更长复制时间和更多真实自由能；另一方面，生命也可以保持 `F=0` 接受较高变异率。选择作用在“探索速度 / 复制成本 / 遗传保真”这个真实 trade-off 上，而不是作用在引擎写死的 mutation ceiling 上。

当任一基础 mutation hazard 非零时，`E_fidelity_level` 必须严格大于 0；否则提高 F 只需一次控制输出就能免费保护任意长 genome，违反信息复制的物理代价。

---

# 11. 环境时间结构：让历史信息具有可计算价值

CNO v1 的外部能量源不是全图均匀 pump，而是一个在 torus 上按恒定速度移动的局部 pump patch。

pump 只做：

```text
S3 -> S0
```

每个被转换 microquantum 的化学势增量来自世界外部能源：

```text
Delta E_external = dm*(epsilon0-epsilon3)
```

生命看不到 global time、pump velocity 或 pump phase；只能读取局部物质及梯度。

恒速移动 source 使世界满足：

```text
I(future_resource ; history | current_observation) > 0
```

因为当前位置/梯度给出 source 的当前空间关系，而连续历史能够估计 source 的运动方向。移动具有真实耗时，纯反射追当前位置会产生系统性滞后；记忆与预测只有通过未来物质收益获得选择价值，引擎没有 prediction reward。

局部资源耗竭天然来自有限 `M_free`；再生只来自 moving pump 对经过位置的低势物质重新充能。

---

# 12. 信号与热

signal 是局部扩散信息场：

```text
signal_relaxed = diffuse(signal_old) * decay
signal_new     = signal_relaxed + paid_emission_this_step
```

本步 emission 不在“产生它之前”被扩散；它从本步末端开始存在，并在下一物理间隔的场演化阶段参与扩散/衰减。

发射支付 work，发射 work 进入热；signal amplitude 本身不计可回收能量。

thermal field 接收：

```text
compute work
memory access work
organization decay energy
repair loss
movement work
chemical/conversion losses
corpse decomposition chemical drop
```

thermal 只扩散并向世界外散失，不能直接重新变成 work。它可以被 sensor 读取，因此高计算密度具有局部可观察的物理后果。

thermal diffusion 守恒；thermal boundary/decay loss 记为 external energy out。

---

# 13. 移动是 overdamped paid displacement，不引入未记账 kinetic reservoir

CNO v1 不保存可回收动能。`vx/vy` 是上一步实际 displacement，只作为传感历史。

程序给出 move request，实际位移：

```text
dx_req = move_scale * request_x / max(body_mass, resolution_mass)
dy_req = move_scale * request_y / max(body_mass, resolution_mass)
```

移动 work：

```text
cost = movement_cost_per_mass_distance * body_mass * sqrt(dx_req^2+dy_req^2)
```

work 不足时 displacement 同比例缩小；支付的 work 转为 local heat。

这样没有“免费永久惯性”，也没有隐藏 kinetic-energy 账本。

---

# 14. 同步步因果顺序

每步固定：

```text
1. 冻结 active/free slot ownership
2. 外部 moving pump 更新化学势
3. signal / thermal 场按 read-old 演化
4. 从当前物质场计算局部梯度
5. working/long memory 被动泄漏；junction 先验证 endpoint/PID/几何，再被动失序；随后用 step-start junction state 计算 junction input
6. 依据 step-start O 产生本步 compute cycles
7. microcode 按 pc 顺序执行，逐 instruction 支付 work，产生低层 request
8. 先结算 conversion（代谢），再按固定物理顺序提交 transport -> field signal -> movement -> repair；任何物质边界若使 `Q=0`，立即执行 occupancy retirement，后续本步效应不可再使用该 carrier
9. 用 transport/movement 后的真实几何先剪断失效 junction，再提交 junction growth；随后按当前 junction conductance 支付并保存本步 junction surface message
10. reproduction copy 前进；已完成 buffer 的 parent 可分裂到 step-start free slot
11. body organization 被动退化
12. 无序 body material 被动分解到环境 S3
13. reproduction/decomposition 改变质量后再次闭合 junction 的 endpoint/PID/几何不变量；失效接口剩余组织能转 local thermal；随后提交全部 local heat
14. t += 1
```

新 child 不进入本步 active list，因此不会同一步获得计算、修复或第二次复制。

所有会争用同一环境库存的提交必须按无身份偏置的比例缩放或稳定 canonical order；slot 号只能用于确定性 tie-break，不得成为传感输入。

conversion 被放在其他主动效应之前，是因为它是 body 内部从化学势产生/消耗 work 的代谢边界。后续 effect 不允许预借未来 conversion；相反，本步已经真实产生的 work 可以支付本步后续物理效应。`transport -> signal -> movement -> repair` 是冻结的世界时间序，而不是实现偶然顺序，之后不得按生态结果调换。

`STRUCTURE <=> Q>0` 必须在每个可能改变 body material 的提交边界立即闭合，而不是只在步末闭合。若某边界使 `Q` 归零：`phase=EMPTY, O=0`，该 carrier 剩余 work 立即转为当前位置 local thermal；冻结 active list 中仍保留它的旧 slot 只用于同步步所有权，后续 kernel 必须因 `phase=EMPTY` 跳过。步末 retirement 只是最终一致性审计。

junction 的有效性同样必须在所有会改变 endpoint geometry/occupancy 的物理边界闭合。transport/movement 之后，旧 edge 若已失去局部连续性，就不能继续生长或发送本拍 message；reproduction/decomposition 在本步后段缩小 body radius 或清空 endpoint 后，也不能把已经失效的 `E_junction` 带过 checkpoint。第二次 final prune 不是额外死亡规则，而是同一 junction 几何不变量在最后一个质量边界后的闭包。

---

# 15. 能量闭合式

定义：

```text
E_chem  = sum mass * chemical_potential
E_work  = sum structure work
E_order = sum O_mass * epsilon_order
        + sum J_e/junction_order_scale * epsilon_junction
E_heat  = sum thermal field
```

则每个同步步必须满足数值容差内：

```text
(E_chem + E_work + E_order + E_heat)_{t+1}
-
(E_chem + E_work + E_order + E_heat)_t
=
E_external_pump_in
-
E_external_thermal_out
```

内部 compute、repair、movement、decomposition、conversion、junction growth/decay/break 只能在这四个 reservoir 之间搬运或转热，不能产生正能闭环。

物质总量则必须整数精确相等。

---

# 16. 计算/记忆/身体 trade-off 是定律结果，不是 reward

同一物质结构面临：

```text
更多 body mass
    -> 可容纳更多 O、更多资源
    -> 移动同距离更贵

更多 O
    -> compute throughput 更高
    -> 可承载更多 working/long-memory 硬件
    -> 被动 order decay 的绝对量更大
    -> 需要更多 repair work

更长 genome
    -> 更多 long-memory slots
    -> reproduction copy 更慢、更贵
    -> 在相同 compute throughput 下完整扫描 latency 更长

更多 sensor/memory access
    -> 更多 instruction work -> 更多 thermal load

更多 reproduction
    -> 父体真实失去 material/order/work

更多/更强 junction
    -> 可形成低延迟持久局部计算图
    -> junction organization 自身会失序
    -> growth 消耗 work
    -> fan-out communication cost 随总 strength 增长
```

没有任何显式“复杂度惩罚”或“智能奖励”；复杂度的代价来自物理时间、复制、组织维护和 work。

---

# 17. CNO v1 的科学验收，不以“必须进化出智能”为通过条件

理论/实现通过条件：

1. `STRUCTURE <=> Q>0`，不存在 corpse phase。
2. `0<=O<=Q` 在所有物质边界成立。
3. `O=0` 时执行 instruction 数严格为 0。
4. 相同 genome、相同 work 下，提高 O 只通过物理 compute throughput 提高单位时间执行数。
5. 每条实际执行 instruction 都减少 work，并把同量加入 local thermal。
6. work 不足的 instruction 不产生 destination effect。
7. genome 不再每 world step 全量重跑，pc 跨步连续。
8. working/long memory 会被动泄漏；长期保持必须由程序刷新。
9. learned memory 不遗传。
10. organization repair 的 stored-energy gain 与 work/heat 完整闭合。
11. corpse decomposition 保留物质、降到 S3、势差转热。
12. 全世界 material integer exact conserved。
13. 完整 energy ledger 只由 external pump in / thermal out 改变。
14. reproduction child 的 material/order/work 全来自 parent。
15. child 不在出生同一步执行。
16. genome insertion/deletion/duplication 能真实改变长度，且 mutation 不引入高层语义。
17. moving pump 不暴露 time/velocity/phase 给生命。
18. 引擎中不存在 reward/fitness/species/predator/cooperator 分支。
19. checkpoint 必须持久化所有影响未来的 pc/cycle/memory/order/reproduction state。
20. observer 只解释，不写回世界。
21. junction endpoint 必须同时通过 slot、PID、几何验证；slot reuse 不得继承旧 edge。
22. junction order growth 的 stored-energy gain 与 endpoint work/thermal 完整闭合；decay/break 把剩余 order energy 转热。
23. junction signal 有至少一同步步 latency；fan-out cost 随实际总 edge strength 增长。
24. junction storage capacity 与 body/genome capacity 同样只能触发 reject->expand->replay，不能成为 selection pressure。
25. 同一 junction pair 的双端 growth proposal 必须同步按比例结算；active slot/edge slot 顺序不得决定付款或剩余容量归属。
26. 每个 accepted carrier 必须满足 `genome_len+repro_progress<=H(O)`；O 损伤会真实销毁超容量遗传信息，修复 O 不得恢复旧信息。
27. 每个 endpoint 必须满足 `sum_incident J<=A(O)`；O 缩小时 junction 同步按比例失序，growth 只能使用同一快照下的剩余 anchor capacity。
28. working-memory 科学容量必须严格等于 `floor(k_work_mem*O_mass)`；`working_registers` 只能是可扩 storage allocation，扩大它不得改变 scientific digest。
29. replication fidelity 必须在 reproduction-copy session 开始时冻结、逐 copied word 支付真实 work，并在完整 u32 counter-RNG hazard lattice 上同时降低 point/structural mutation 的非零 hazard；checkpoint 必须持久化该 session state，GPU allocation 不得参与复制保真度或 mutation 结果。

CNO v1 **不以**“长跑中必须出现预测、合作或智能”为理论通过条件。那些是后续科学结果。世界只负责保证跨时间策略具有真实可选择的因果价值。

---

# 18. M6 与 CNO 的边界

M6：守恒物质生态机制基线，保持现有冻结语义和历史 checkpoint migration。

CNO：新的科学世界。禁止 `class CNOEngine(M6Engine)`；禁止通过 feature flags 把 M6 改造成 CNO。

允许复用的只有语义完全相同的基础设施，例如 Vulkan 初始化、counter RNG、文件原子写入模式；任何科学状态与动力学必须由 CNO 自己定义。

这条边界防止 CNO 变成 M6 上的补丁堆。

## 18.1 工程容量不是生物上限

`n_max`、`genome_max_instructions`、`working_registers` 与 `max_junctions` 只是当前进程的 GPU 存储 allocation，不属于世界物理。若一个已计算步需要超过任一 allocation：

1. 该步因工程 censorship 被拒绝，不得成为科学状态；
2. 只记录更大的 storage allocation；
3. 当前 Vulkan worker 退出；
4. 新进程从最近 exact checkpoint 恢复同一 `S_t`；
5. 以更大 allocation 重放被拒绝的步。

因此“没有空 body slot”“插入后超过当前 genome array”或“O 增长后超过当前 register array”永远不能成为选择压力。科学轨迹不能感知 engineering capacity。

科学 state digest 同样不得包含尾部空 storage、未使用 genome/register allocation 或空 junction slots。它只哈希：物理配置（排除 storage/horizon 参数）、当前 occupied slot 集及其未来相关状态、每个 carrier 在当前 O 下真实可访问的 working-register prefix、每个 genome 的真实可执行前缀、每个开放 reproduction buffer 的真实已写入 prefix、按 endpoint PID canonical 排序后的 alive junction records、世界持久场与 PID counter。单纯扩大 `N/L/R/B` 后，同一个 `S_t` 的 scientific digest 必须逐字节不变。

## 18.2 拒绝态不是科学态；PID/time 有明确有限坐标域

`CNOEngine.step()` 本身承担 transition acceptance contract，而不是依赖某个 runner 恰好记得检查计数器。每个 candidate step 开始时清空 process-local engineering detectors；若 body/genome/working-register/junction allocation 在该 candidate 中命中，engine 把当前内存标记为 **rejected transition** 并立即抛出容量异常。此后该 engine 实例禁止继续推进，也禁止 checkpoint。生产 supervisor 只能丢弃整个 worker，从最近 exact accepted checkpoint 扩 allocation 后重放。这样“拒绝整步”是 engine invariant，不是外围脚本习惯。

科学身份与时间坐标使用非负 signed-i64：

```text
PID in [0, 2^63-1]
accepted world time t in [0, 2^63-1]
```

next-PID counter 用两个 u32 保存，并额外允许精确值 `2^63` 作为唯一 terminal sentinel，含义是“全部合法 PID 已分配完”；这个 sentinel 从不写入任何 carrier PID。`2^63-1` 可以作为最后一个真实 child PID 出生，随后 counter 进入 sentinel。之后若世界再次要求创造新 carrier identity，该 candidate transition 被拒绝并以 **scientific coordinate-domain end** 终止，不能静默取消繁殖，也不能回绕到负 PID。这个边界不可通过扩显存解除，因此绝不能伪装成 engineering capacity。

同理，当 accepted state 已到 `t=2^63-1`，不存在下一个可表示的同步 transition；engine 在任何世界 mutation 之前终止。所有仅需要低位的 deterministic tie-break 必须分别对 `PID` 和 `t` 取模后再组合，禁止先做可能溢出的 `PID+t`。
