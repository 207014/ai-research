# M5 全原语统一物理尺度预注册协议

状态：**结果出现前冻结**  
前置：`m5-universal-composition-mechanism-validated`  
原则：P1–P7 在所有正式世界中一次性同时存在；不按高层行为逐项开功能，不按“聪明/合作/复杂”程度选参数。

## 1. 为什么只扫两个尺度

M5 已经通过机制门禁。下一问题不是“再给生命什么能力”，而是数字物理中不存在天然常数告诉我们：构造、复制、连接、运动、写状态等动作相对于基础维持成本到底应该多贵。

如果逐项调：

- bond 便宜一点；
- 构造贵一点；
- 通信再便宜一点；
- 看见某种结果后再改复制误差；

就会把我们想看的答案重新写进世界。

因此正式尺度协议只允许两个无高层语义的整体乘数：

1. `c`：所有 **M5 新增可选动作耗散成本** 同比例缩放；
2. `m`：所有 **遗传复制误差概率** 同比例缩放。

不允许根据合作、捕食、群体、分工、学习或任何“看起来更智能”的结果改变单项物理常数。

## 2. 固定环境与工程容量

所有 regime 固定：

```text
seed(screen) = 0
grid = 192
n_init = 1200
n_max = 6000
total_matter_quanta = 6000
max_bonds = 24000
genome_max_instructions = 128
chemical_channels = 3

init_energy = 0.30
resource_base = 1.0
resource_patch = 0.8
resource_regen = 0.0006
init_resource_frac = 1.0
uptake_cap = 0.012
uptake_scale = 0.012

damage_base = 0.0035
damage_patch = 0.6
maintenance = 0.0015

chemical_diffusion = 0.25
chemical_decay = 0.97
chemical_emit_scale = 0.02
substrate_write_scale = 1.0

force_scale = 0.20
v_max = 1.0
noise = 0.02

unit_radius = 0.45
contact_radius = 1.00
repulsion_k = 0.20
contact_damage_k = 0.0005

bond_radius = 1.10
bond_rest_length = 0.90
bond_spring_k = 0.15
bond_break_distance = 1.80
bond_flux_k = 0.01
bond_flux_max = 0.02
bond_flux_loss = 0.05
bond_energy_floor = 0.0

construction_radius = 0.90
construction_threshold = 0.5
construction_energy_scale = 0.05
construction_min_seed_energy = 0.02
construction_max_seed_energy = 0.20
copy_bandwidth_instructions = 4
construction_timeout_steps = 2048
```

初始祖先使用 `m5_ancestor.default_ancestor_genome()`，它只是一段普通 reaction-v2 genome 初始条件。启动后它没有任何隐藏 `theta/w/u/sigma` 特权。

## 3. 成本基准与统一乘数 c

基准 `c = 1` 使用机制实现前已经写入 M5 的物理成本：

```text
reaction_exec_cost_per_instruction = 0.00001
state_write_cost_per_unit          = 0.00001
substrate_write_cost_per_unit      = 0.00001
chemical_emit_cost_per_unit        = 0.00020
movement_cost                      = 0.00040
bond_create_cost                   = 0.00200
bond_maintenance_cost              = 0.00002
construction_start_cost            = 0.01000
copy_cost_per_instruction          = 0.00050
```

全部九项一起乘：

```text
c ∈ {0.25, 1.00, 4.00}
```

得到：

| 成本 | c=0.25 | c=1.00 | c=4.00 |
|---|---:|---:|---:|
| reaction exec / instruction | 0.0000025 | 0.0000100 | 0.0000400 |
| state write / unit | 0.0000025 | 0.0000100 | 0.0000400 |
| substrate write / unit | 0.0000025 | 0.0000100 | 0.0000400 |
| chemical emit / unit | 0.0000500 | 0.0002000 | 0.0008000 |
| movement / actual distance | 0.0001000 | 0.0004000 | 0.0016000 |
| bond create / strength | 0.0005000 | 0.0020000 | 0.0080000 |
| bond maintain / strength / step | 0.0000050 | 0.0000200 | 0.0000800 |
| construction start | 0.0025000 | 0.0100000 | 0.0400000 |
| copy / instruction | 0.0001250 | 0.0005000 | 0.0020000 |

`maintenance=0.0015`、环境 damage、资源再生、bond flux loss、seed energy 转移不乘 `c`：

- maintenance / damage 是冻结生态背景；
- resource regen 是外部自由能通量；
- bond flux loss 是无量纲传输效率；
- construction seed energy 是 builder → NASCENT 的内部能量转移，不是耗散成本。

### 3.1 数量级检查

初始祖先 genome 长度 `L0 = 6`。

在 `c=1`：

```text
每步执行 genome 成本 = 6 × 1e-5 = 0.00006 = 0.04 × maintenance
复制完整 L0 成本      = 6 × 0.0005 = 0.003 = 2 × maintenance
构造启动成本          = 0.01 ≈ 6.67 × maintenance
最大一步运动成本       = 0.0004 ≈ 0.267 × maintenance
单条满强度 bond 创建   = 0.002 ≈ 1.33 × maintenance
单条满强度 bond 维持   = 0.00002 ≈ 0.0133 × maintenance / step
```

`c=0.25..4` 跨 16 倍总范围，目的是覆盖“动作近乎便宜”到“复杂结构明显昂贵”，而不是寻找最漂亮的行为。

## 4. 复制误差基准与统一乘数 m

M5 点误差按**每条复制 instruction**发生；结构误差按**每次新构造**发生。基准来自机制实现前冻结的 M5 复制物理：

```text
point_base     = 0.002 / copied instruction
insert_base    = 0.001 / construction
delete_base    = 0.001 / construction
duplicate_base = 0.001 / construction
```

统一使用：

```text
m ∈ {0.5, 1.0, 2.0}
```

| m | point / instruction | insert | delete | duplicate | structural total |
|---|---:|---:|---:|---:|---:|
| 0.5 | 0.001 | 0.0005 | 0.0005 | 0.0005 | 0.0015 |
| 1.0 | 0.002 | 0.0010 | 0.0010 | 0.0010 | 0.0030 |
| 2.0 | 0.004 | 0.0020 | 0.0020 | 0.0020 | 0.0060 |

初始 `L0=6` 时至少一个点误差的近似概率分别约为：

```text
m=0.5: 1-(1-0.001)^6 ≈ 0.60%
m=1.0: 1-(1-0.002)^6 ≈ 1.19%
m=2.0: 1-(1-0.004)^6 ≈ 2.38%
```

随着 genome 变长，点复制误差自然随复制信息量增加；这是有限复制保真度的物理代价，不额外给长 genome 免费保护。

## 5. 预注册 9 个 regime

笛卡尔积：

```text
c ∈ {0.25,1.00,4.00}
m ∈ {0.5,1.0,2.0}
```

固定命名：

```text
c025_m05  c025_m10  c025_m20
c100_m05  c100_m10  c100_m20
c400_m05  c400_m10  c400_m20
```

**不得因为某个 screen 看起来更复杂而只保留它。**

## 6. Phase A：screen

全部 9 个 regime：

```text
seed = 0
steps = 2000
observer sample interval = 100
```

所有 P1–P7 同时开启，没有 ablation。

### 6.1 screen-viable 的必要条件

一个 regime 只有同时满足以下条件才叫 screen-viable：

1. 全程 sampled `ACTIVE > 0`；
2. `final ACTIVE >= 0.15 × n_init = 180`；
3. 结束时至少存在一个成功激活的后代 `PID >= n_init`；
4. 每个 observer sample 的整数物质总量严格等于 `total_matter_quanta=6000`；
5. energy/resource/fields 全部有限；energy/resource 非负；persistent substrate 保持 `[-1,1]`；
6. genome length 全部位于 `[0, genome_max_instructions]`；
7. `unit_capacity_blocked == 0`；
8. `genome_capacity_blocked == 0`；
9. `bond_capacity_blocked == 0`；
10. 无程序异常或 checkpoint/observer 写出异常。

不要求：

- 有 bond；
- 有合作/对抗；
- 有大群体；
- 有分工；
- 有学习；
- genome 必须变长；
- substrate 必须被使用；
- 任何“智能指标”提高。

这些只能作为观察量，不能决定 regime 是否晋级。

### 6.2 工程容量命中规则

任何 regime 命中 unit/genome/bond engineering cap，则该 regime 不是“生态失败”，而是**结果被工程容量审查**，不得做科学解释。

若 Phase A 任一 regime 命中容量：

- 不允许只为该 regime 单独加容量；
- 当前 9-world screen 整批作废；
- 只能在新的 protocol revision 中全局提高对应工程容量；
- 所有 9 个 regime 从 seed0 / step0 全部重跑。

因此不会通过后验扩容去救某一个“有趣世界”。

## 7. Phase B：validation

所有 Phase A screen-viable regime **一个不漏**进入：

```text
seeds = {1,2,3}
steps = 8000
参数完全不变
```

不能在看到 seed0 结果后改成本、变异、祖先、几何、资源或容量。

整体尺度协议达到最低可用门槛，当且仅当：

1. 9 个 Phase A 结果全部落盘；
2. 至少 1 个 regime screen-viable；
3. 至少 1 个 screen-viable regime 在 seeds 1/2/3 三个 validation 世界中都满足同样的存活/守恒/容量门禁；
4. M5 机制测试与全部历史回归仍然绿色。

如果没有任何 regime 满足，不得从失败结果中挑“差一点”的参数微调；必须回到理论层重新产生一个完整的新 protocol revision。

## 8. 只观察、不作为筛选条件的量

每个世界记录：

- ACTIVE / NASCENT / free matter；
- successful constructed descendants；
- genome length min/median/mean/p90/max；
- unique genome sequence count；
- bond count；
- bonded-unit fraction；
- observer-only connected-component count；
- largest component size / fraction；
- persistent-state nonzero fraction；
- persistent-substrate modified-cell fraction；
- chemical field activity；
- unit/genome/bond capacity counters；
- integer matter ledger；
- energy / resource finite bounds。

这些量可以帮助我们后来描述“发生了什么”，但 **不得用于 Phase A 参数择优**。

## 9. 结果解释边界

即使某个世界出现大 bond 网络、明显分工、持续信号或复杂 genome，也只能先叫“观察到的模式”。

只有在后续做因果破坏/反事实验证后，才能称：

- 合作；
- 寄生；
- 捕食；
- 群体复制；
- 学习；
- 记忆；
- 连续思维；
- 智能。

本协议的唯一目标是：

> 在不写高层答案的前提下，找到至少一个既能长期活、又没有被工程容量或数值问题截断的 M5 物理尺度，然后让它进入真正长期自由进化。
