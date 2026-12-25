# CNO v1 实现审计

日期：2026-11-01

## 1. 结论

CNO v1 的基础物理与计算代谢层已经从理论到代码闭合，可作为新的 Computer-Native Organism 科学世界起点。

它不是 M6 的 feature patch，也没有继承 `M6Engine`。M6 保留为“守恒物质生态机制基线”；CNO v1 独立定义物质、化学自由能、低熵组织、计算时间、有限记忆、热、尸体分解、遗传复制和动态时间环境。

当前通过的含义是：**这些底层机制已经不再结构性禁止跨时间计算、记忆、学习型内部状态和开放进化。**

当前没有宣称长期运行已经出现智能、预测、合作、语言或 通用智能；这些必须成为后续科学结果，不能写进验收条件。

---

## 2. 冻结理论

理论文件：

```text
CNO_V1_THEORY.md
```

冻结理论 SHA-256：

```text
931688eb84a4d90f138d6f90907fd873715cacef89c3b5da7f7441e976a1f905
```

核心状态：

```text
Q = body material
E = work energy
O = low-entropy organized body matter
pc = persistent physical-time program counter
R = bounded working memory
M = bounded long memory
```

运行时 occupancy 唯一为：

```text
EMPTY     <=> Q == 0
STRUCTURE <=> Q > 0
```

`corpse` 不是 phase：

```text
Q > 0, O = 0
```

自然表示有物质但无计算/控制组织的残骸。

---

## 3. 已实现的根机制

### 3.1 计算已经物理化

计算吞吐由低熵组织产生：

```text
cycles ~ k_compute * O_mass
```

`O=0` 时 instruction throughput 严格为 0。

程序不再每个 world step 免费重跑完整 genome；`pc` 跨物理步持久，因此复杂程序真实增加响应 latency。

每条真正执行的 instruction 都支付 work，支付量进入局部 thermal reservoir。work 不足时整条 instruction 不发生、`pc` 不前进。

### 3.2 记忆已经物理化

working register 与 long memory：

```text
-1 <= value <= 1
```

可访问记忆槽位由 step-start `O` 决定；组织损失会真实清除超出当前硬件容量的信息，之后修复组织不会恢复已经丢失的经验。

两类记忆均有被动 leakage，读写占真实 instruction，long-memory write 额外耗能。

learned memory 不遗传；child 继承的是能产生学习过程的 microcode，而不是 parent 的经验内容。

### 3.3 组织、损伤、尸体与分解来自一个定律

```text
0 <= O <= Q
```

被动组织退化把 order free energy 转成 heat。

主动修复把 work 转成 order energy + repair heat loss。

无序物质：

```text
U = Q - O
```

只允许 U 被动分解；尸体产物进入最低势环境物质 S3，原化学势差转 heat。

不存在“死亡瞬间变成高势免费能量”。

### 3.4 熵积分状态不会被分裂/排料/修复重置

`order_decay_credit` 是承载在 O 上的广延状态；`decompose_credit` 是承载在 U 上的广延状态。

主动 body outflow、repair、division 都按剩余/分出的实际承载量缩放或分割 fractional credit，因此不能通过排料、修复、繁殖刷新熵时钟。

### 3.5 遗传复制先复制信息，再真实分物质

reproduction 先有限带宽复制 genome 到 buffer，每条 copy 有 work cost 和普通 mutation；buffer 未完成以前没有 child。

完成后 child 的：

```text
material
O
work energy
```

全部来自 parent 的真实分割，不赠送能量/组织。

child 在出生同步步不进入 active list，最早下一步开始计算。

### 3.6 动态世界使历史信息具有因果价值

外部自由能源是局部移动 pump：

```text
S3 -> S0
```

生命看不到 global time、pump velocity 或 pump phase，只能读局部物质/梯度/信号/热。

世界因此具有跨时间预测价值，而引擎没有 prediction reward。

### 3.7 四库能量闭合

世界内部储能：

```text
E_total = E_chemical + E_work + E_order + E_thermal
```

世界边界唯一改变：

```text
Delta E_total = cumulative external pump in - cumulative thermal out
```

compute、memory、repair、movement、conversion、organization decay、corpse decomposition 只在内部 reservoir 间搬运或转热。

物质总量使用 fixed-point microquanta，整数严格守恒。

---

## 4. 实现文件

```text
alife/gpu/cno_config.py
alife/gpu/cno_rng.py
alife/gpu/cno_codec.py
alife/gpu/cno_units.py
alife/gpu/cno_fields.py
alife/gpu/cno_kernels.py
alife/gpu/cno_ancestor.py
alife/gpu/cno_engine.py
alife/gpu/cno_checkpoint.py
tools/run_cno_long.py
tests/gpu/test_cno_foundation.py
```

关键版本：

```text
cno_engine.py      sha256:21945cf3192a9342733607cb743d64221abdd2c26dcc645383e8b22d05bd526a
cno_checkpoint.py  sha256:a3a1632962ea3b11040d16d008444b452b8bc05f8a38f6ecc7561916d18a22e0
test foundation    sha256:f0b7eba1b7c7ed557442804ec02bbe22d74f2e8b472162ff34e813c84a502ffb
```

`CNOEngine` 独立于 `M6Engine`。

---

## 5. 定律门

`tests/gpu/test_cno_foundation.py` 共收集 28 个 theorem gates。

当前生产代码已覆盖通过 **28 / 28**。

执行过程中出现过三次红灯，但均由代码/理论推理证明为 gate 自身错误，不是通过修改世界物理迎合测试：

1. repair gate 使用 `O=0.5 mass, k_compute=1`，只有 0.5 cycle，按冻结公式 floor 后本来就是 0 instruction；gate 改为 `k_compute=2` 才真实要求本步执行 repair。
2. Taichi Vulkan `shape=()` audit scalar 的 NPZ host representation 是一元素数组；checkpoint scalar restore 改为显式恢复唯一标量值，科学状态不变。
3. high-level primitive gate 的原始 substring 搜索把 docstring 中的 `planning` 当成 `PLAN` opcode；gate 改为 AST 扫描可执行标识符与非-docstring字符串。

未为测试修改任何生态结果、能量定律、计算吞吐公式或选择压力。

生产 CNO surface 对以下高层行为 primitive 的最终精确词扫描为 0：

```text
HUNT
ATTACK
COOPERATE
PLAN
PREDICT
LANGUAGE
MATE
SPECIALIZE
fitness_bonus
species_id
team_id
```

---

## 6. Vulkan 后端门

使用与 M6 正式运行相同的环境：

```text
D:\智能涌现\.venv-gpu\Scripts\python.exe
Taichi 1.7.4
Vulkan
```

最小 CNO world 真正编译并执行 1 step 后：

```text
CNO_VULKAN_STEP_OK
step = 1
material_total_micro = 400
capacity_blocked = {unit:0, genome:0}
```

这证明 runtime-range / field layout / kernel chain 不只是 Python 语法可解析，而是已由 Vulkan 后端执行。

---

## 7. gate32 系统级连续世界门

结果目录：

```text
results/cno_v1_gate_20261101
```

### 第一进程

```text
new world step 0
-> step 20 checkpoint
-> step 40 checkpoint
```

step 40：

```text
material            131072 / 131072
capacity blocked    0 / 0
stored energy       71.125991900050997
expected energy     71.12599149133415
energy residual     +4.091758e-7
tolerance           5.442648e-4
```

### 第二个全新 Vulkan 进程

明确输出：

```text
CNO resume step=40
```

继续到 step 60：

```text
material            131072 / 131072
capacity blocked    0 / 0
stored energy       75.47739667313793
expected energy     75.47739626044422
energy residual     +4.126937e-7
tolerance           5.758468e-4
```

latest exact checkpoint：

```text
step 60
state SHA256 9e21e2b85240ff1a937441877ccc03bdfb8791b1fc047fc1b6ed4e5c3e2b0d66
```

因此 checkpoint 不是“能保存文件”，而是能让同一个物理世界跨进程连续演化。

---

## 8. 工程容量不是生物上限：真实 censorship/replay 门

结果目录：

```text
results/cno_v1_capacity_gate_20261101
```

`capacitygate32` 与 gate32 科学参数相同，只故意让初始工程 allocation：

```text
n_init = 32
n_max  = 32
```

第一次实际需要 child slot 时：

```text
requested_after_rejected_step = 7
rollback_checkpoint_step      = 0
```

worker 明确输出：

```text
CNO engineering capacity hit; rejected step and expanding
CNO supervisor: fresh GPU worker allocation
CNO resume step=0
```

工程 allocation：

```text
n_max: 32 -> 1056
```

被 censorship 的 step 7 没有成为 accepted scientific state。

fresh worker 从 exact step 0 重放后到 step 20：

```text
material            131072 / 131072
capacity blocked    0 / 0
stored energy       66.66475819158401
expected energy     66.66475831837418
energy residual     -1.267902e-7
tolerance           5.086117e-4
structures          64
```

latest checkpoint：

```text
step 20
SHA256 ee8fc19b060f2618f5e414208ff86124e1dce89027edcd283d500d6ea8d699ac
```

因此 GPU storage capacity 已经实际证明不会成为生物 selection pressure。

---

## 9. M6 边界

M6 科学机制冻结，不把 CNO 功能反向塞进 M6。

CNO 不通过：

```text
class CNOEngine(M6Engine)
feature flag
legacy lifecycle compatibility
```

把自己伪装成 M6 新模式。

M6 checkpoint / observer / migration 历史仍属于 M6；CNO checkpoint format v1 完全独立。

---

## 10. CNO v1 明确不宣称的能力

CNO v1 目前没有 persistent mechanical junction/bond graph，也没有 elastic-energy reservoir、body-body excluded-volume/contact mechanics 或可学习的物理 synapse edge。

这是**有意冻结的理论边界**，不是遗漏后要求系统假装完整：

- CNO v1 的运动使用 overdamped paid displacement，没有 kinetic/elastic reservoir；
- 直接把 M6 spring junction 搬进来会产生未计账机械做功；
- 真正的多结构连续神经组织必须同时引入并闭合：

```text
contact geometry
excluded-volume / constraint work
adhesion formation/break energy
elastic-energy reservoir
junction information bandwidth
edge maintenance / damage / thermal dissipation
```

这些必须先形成独立完整理论，再进入代码，禁止单独加一条 `bond` 或 `synapse` 补丁。

因此当前 CNO v1 的准确能力边界是：

> 单个物质结构可在真实物理时间中进行有成本、有带宽、有记忆容量的持续计算；结构可以遗传、分裂、损伤、失序、形成尸体并分解；多个结构可通过局部扩散场间接通信；世界具有历史信息价值和真实能量/物质代价。

它已经从“人工生命动力学”进入“计算本身属于生命物理”的阶段，但还不宣称已经具备由多个物质结构组成的连续机械神经组织。

---

## 11. 下一理论门

下一层不允许叫“给 CNO 加 junction”。正确问题是：

> 如何把机械接触、粘附、弹性储能和局部高速信息导管统一成一个守恒物理层，使分裂出来的计算结构能够真正长成连续组织，而不是由引擎直接指定一个神经网络？

这层理论通过以前，禁止添加 `synapse`, `bond`, `neuron role`, `network layer` 等高层补丁。
