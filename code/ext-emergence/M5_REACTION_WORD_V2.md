# M5 通用局部反应字 v2：一次性物理接口设计

日期：2026-10-31  
状态：与 `M5_UNIVERSAL_COMPOSITION_GATE.md` 配套的实现前冻结设计。

## 1. 为什么不能继续给旧 32-bit M3 word 塞输出

旧 M3 word 只有 5-bit source + 5-bit destination，动作出口已经占到 destination 29，剩余空间不足以同时容纳 M5 的：

- 构造方向/构造投入；
- bond 形成/断开；
- bond 能量势；
- 表面/连接信号；
- 自由物质感知；
- 接触力学感知；
- 多模板权重。

继续复用空 bit 做多层复用会让物理语义依赖特殊 opcode，产生补丁式架构。

因此 M5 不修改 M3 word 的历史语义，而使用**逻辑 64-bit reaction word v2**。为了避免依赖 Vulkan 的原生 u64 能力，每条指令在 GPU 中存成两个 `u32`：

```text
word_lo[g]
word_hi[g]
```

M1-M4 旧模式继续使用原来的 `genome_words`；M5 是明确的新物理模式。

---

## 2. 编码

### low 32 bit

```text
bits  0.. 5 : source kind      6 bit
bits  6..11 : destination kind 6 bit
bits 12..21 : gain             signed 10 bit
bits 22..31 : bias             signed 10 bit
```

建议量化：

```text
gain = signed10 / 32      # 约 [-16, 15.96875]
bias = signed10 / 64      # 约 [-8, 7.984375]
```

### high 32 bit

```text
bits  0.. 7 : source address/selector      signed/unsigned 8 bit
bits  8..15 : destination address/selector signed/unsigned 8 bit
bits 16..23 : local selector               unsigned 8 bit
bits 24..31 : 保留；当前无语义，突变时为中性位
```

保留位不得偷偷承载实验特性；以后只有通过新的理论必要性证明才能启用。

---

## 3. 取消固定 8 个 scratch 槽

M3B 的：

```text
scratch[8]
```

本身也是固定复杂度上限。

M5 改为：

```text
scratch[g]  for g in 0..genome_len-1
```

每步清零；地址使用 `当前 word 位置 + signed8 offset`。

因此：

```text
增加 genome word
=> 同时增加可执行规则数
=> 增加单步临时计算容量
=> 增加 M4A 持续状态容量
```

三者一起随遗传描述增长。

---

# 4. Source kinds：只允许读取底层局部物理量

编号只描述物理量，不描述生物学用途。

```text
0  CONST_ONE
1  OWN_ENERGY
2  LOCAL_FREE_ENERGY_RESOURCE
3  LOCAL_FREE_MATTER
4  LOCAL_DAMAGE_FIELD
5  LOCAL_PERSISTENT_SUBSTRATE
6  RESOURCE_GRAD_X
7  RESOURCE_GRAD_Y
8  VELOCITY_X
9  VELOCITY_Y
10 CONTACT_PRESSURE
11 CONTACT_SURFACE_SIGNAL_SUM
12 BONDED_SIGNAL_SUM
13 LAST_BOND_ENERGY_NET_FLOW
14 BOND_LOAD_SUM
15 CHEMICAL_LOCAL          # selector 选择化学通道
16 CHEMICAL_GRAD_X         # selector 选择化学通道
17 CHEMICAL_GRAD_Y         # selector 选择化学通道
18 PERSISTENT_STATE_REL    # source address = signed8 相对位置
19 SCRATCH_REL             # source address = signed8 相对位置
```

20..63 暂不赋予语义。

### 局部性

任何 source 都必须来自：

- 自身；
- 当前格；
- 有限接触半径；
- 已存在 bond 的另一端。

禁止：

```text
GLOBAL_POPULATION
SPECIES_ID
LINEAGE_SCORE
GROUP_SIZE
DISTANCE_TO_CLUSTER_CENTER
FITNESS
```

---

# 5. Destination kinds：只允许施加底层局部作用

```text
0  SCRATCH_REL
1  PERSISTENT_STATE_REL
2  FORCE_X
3  FORCE_Y
4  UPTAKE_DRIVE
5  CHEMICAL_EMIT           # selector 选择化学通道
6  PERSISTENT_SUBSTRATE_WRITE
7  SURFACE_SIGNAL
8  BOND_AFFINITY
9  BOND_ENERGY_POTENTIAL
10 BUILD_EFFORT
11 BUILD_OFFSET_X
12 BUILD_OFFSET_Y
13 TEMPLATE_WEIGHT
```

14..63 暂不赋予语义。

所有输出均为连续标量累计：

```text
dst += gain * tanh(src + bias)
```

最终再由对应物理层做范围夹取和成本结算。

不存在：

```text
ATTACK
COOPERATE
MATE
DIVIDE
EAT
MEMORY
NEURON
SPECIALIZE
```

---

# 6. Legacy Stage1 遗传旋钮在 M5 的处理

M5 官方模式必须避免两套遗传系统同时决定生命行为。

## theta

完全退出动力学：

```text
energy >= theta -> divide
```

在 M5 中不存在。

## w

M5 中不再作为可遗传趋化权重。基础随机运动/物理力属于世界；定向行为由 reaction word 的局部输入 -> FORCE_X/Y 产生。

## u

不再作为可遗传摄取率。世界只保留固定物理摄取尺度 `uptake_scale/cap`，实际摄取驱动力由 `UPTAKE_DRIVE` 输出。

## sigma

不再作为独立的“个体突变率基因”。复制误差是模板复制物理的固定噪声尺度。以后若要让复制保真度可进化，必须从“复制需要投入额外物理功”的一般原理重新证明，不能把旧 sigma 偷渡回来。

## marker type

不再作为物种标签式单一整数遗传位。化学场仍可作为世界介质，reaction word 使用 `selector` 选择读/写哪个化学通道。

因此 M5 长期世界的遗传自由度集中到**同一个开放 reaction sequence**。

---

# 7. bond 的最低物理语义

每个 unit 每步由 reaction program 得到：

```text
surface_signal q_i
bond_affinity  a_i
energy_potential mu_i
```

## 7.1 建立

只有距离 <= `bond_radius` 的局部 pair 才是候选。

不使用 species/lineage。

最小第一版配对规则：

```text
pair_affinity = positive(a_i) * positive(a_j)
```

只有 pair_affinity > 0 才允许建立 bond；建立成本由两端共同支付。bond 本身不消耗独立物质量子，只消耗建立/维持所需能量，否则必须另外把 bond 质量加入物质守恒账本。

该规则不声称实现复杂识别。选择性可以通过：

- 何时靠近；
- 自身 affinity 动态；
- 接触 surface signal 的局部输入；
- 已有 bond 网络状态；

共同实现。

如果后续证明“对不同同时接触邻居做不同 bond 决策”在该局部接口下数学上不可表达，才允许扩展 pair-local reaction pass；不能预先加入“同类识别”。

## 7.2 力学

bond 是弹性局部约束：

```text
F_ij = k * strength_ij * (distance_ij - rest_length)
```

成对力大小相等、方向相反。

bond 超过最大张力/距离会物理断裂；负 affinity 可请求主动释放。

## 7.3 能量交换

设 bond 导通 `c_ij`，则：

```text
raw = k_flux * c_ij * (mu_i - mu_j)
```

若 `raw > 0`，实际 i -> j：

```text
J = min(raw, J_max, max(e_i - e_floor, 0))
e_i -= J
e_j += (1-loss) * J
dissipation += loss * J
```

若 `raw < 0` 对称交换。

因此任何一端都不能从不存在的能量里吸取。

## 7.4 bond signal

```text
bonded_signal_i = Σ_j strength_ij * q_j
```

只是一维无语义耦合量。需要更高维通信时，可以用多个物质单元和时间编码扩展，不设置固定 neuron/synapse 类型。

---

# 8. 接触力学与死亡物质回收

所有 unit 有相同的软排斥物理半径。

接触压缩/相对运动产生的显式机械耗散进入能量账本，并可造成能量损失。

死亡条件仍只依赖真实物理状态，例如：

```text
energy <= 0
```

死亡不产生“击杀奖励”。

死亡事件：

```text
unit 消失
local_free_matter += m0
remaining stored energy 全部进入显式耗散（M5 第一版不做“尸体能量奖励”）
所有相关 bond 删除
```

谁之后利用这批物质，由空间和程序决定。

---

# 9. 构造替代分裂

每个 unit 由 program 输出：

```text
build_effort
build_offset_x
build_offset_y
template_weight
```

只有同时满足：

```text
build_effort 足够
本地 free matter >= m0
自身可支付 construction energy
目标位置在局部 construction_radius 内
目标位置没有违反排斥约束
存在可复制模板
```

才**开始**构造一个新的 nascent primitive unit。M5 不允许瞬时完成任意长度 genome 的出生。

## 9.1 构造位置

```text
offset = clamp((build_offset_x, build_offset_y), construction_radius)
```

这样可构造空间形态，而不是引擎随机把“孩子”扔在旁边。

## 9.2 nascent unit 与复制时间

开始构造时：

```text
local_free_matter -= m0
nascent = 1
active = 0
copy_progress = 0
```

未完成单元不执行正常 reaction program，不移动，不参与普通 bond 形成。

每步最多推进：

```text
copy_bandwidth_words
```

个逻辑 reaction word；每个复制 word 都支付复制能量并独立经历复制误差。

目标 genome 长度为 `L` 时：

```text
minimum_copy_steps = ceil(L / copy_bandwidth_words)
```

只有 `copy_progress` 完成后：

```text
nascent = 0
active = 1
```

如果构造失败、源结构消失或工程条件导致构造被取消：

```text
local_free_matter += m0
```

已经支付的能量不返还。

这样遗传复杂度同时支付**存储/执行、能量、复制时间**三类成本。

## 9.3 新 active unit 初态

- persistent state = 0；
- scratch = 0；
- energy 来自构造者显式投入，不凭空生成；
- 占用 `m0` 自由物质；
- genome 由下面的局部模板复制产生。

新 unit 不自动与构造者绑定；若双方局部规则使 bond 形成，它下一步自然连接。

---

# 10. 多模板遗传复制

候选模板：

```text
T = {builder} + {当前 bonded 邻居}
```

不存在 species/sex/parent 数量限制。

每个候选模板有：

```text
weight_j = max(template_weight_j, 0) * local_connection_factor
```

builder 自身始终可以作为一个候选，但不是唯一父体。

构造新 genome 时，按局部模板权重选择片段来源；复制过程继续允许：

- point/bit error；
- insertion；
- deletion；
- duplication。

### 能表达的范围

- 只有 builder 权重非零 -> 单模板克隆式复制；
- 多个 bonded 模板权重非零 -> 新构造单元可重组多个局部来源；
- 群体可以通过 bond 拓扑控制哪些模板处于构造现场。

这里允许的是**构造时多模板重组**。M5 第一版不声称已有 unit 可以在生命周期中直接重写自身 genome；因此文档不得把它夸大成任意水平基因转移。若以后证明生命周期 heritable rewrite 对目标不可缺少，再单独过必要性门禁。

---

# 11. 突变不是一个独立“进化按钮”

复制误差只发生在真实信息复制事件里。

没有构造，就没有“为了保持进化而凭空每步随机改 genome”。

因此：

```text
复制次数越多 -> 发生复制误差机会越多
复制信息越长 -> 复制成本和误差机会越高
```

选择仍只来自：谁的物理结构在资源、竞争和环境中留下了更多可继续构造的后继结构。

没有 fitness scalar。

---

# 12. 该接口是否仍有固定天花板

有工程天花板，但不再有当前这类语义天花板：

```text
MAX_UNITS
MAX_BONDS
MAX_GENOME_INSTRUCTIONS
CHEMICAL_CHANNEL_CAPACITY
```

它们必须只决定显存预分配。

真正的可组合复杂度随：

```text
unit 数量
+ bond 数量
+ genome 长度
+ persistent state 数量
```

共同增长。

正式运行任何一项持续接近容量上限，都必须标记为工程截断，不能解释成自然进化结果。

---

# 13. M5 实现纪律

1. 先冻结本文件和总门禁；
2. 创建独立 `m5-universal-composition` 分支；
3. 可以按代码依赖顺序实现 P1..P7，但这些只是工程提交；
4. **禁止**在只有 P1/P2 或只有 bond 时跑长期进化并据结果调后续规则；
5. 只有 28 项 M5 原子验收全部通过，才创建第一个正式 M5 世界；
6. 正式 M5 世界一次性开启全部 P1-P7；
7. 参数预注册只找数值稳定/守恒/可生存区间，不按合作、捕食、智能表现挑参数。
