# M5 理论门禁审计：P1-P7 是否足以作为一次性开放层

日期：2026-10-31  
对象：`M5_UNIVERSAL_COMPOSITION_GATE.md` + `M5_REACTION_WORD_V2.md`

结论：**理论门禁通过，可以冻结设计并进入工程实现；禁止在 P1-P7 全部完成前做长期进化结论。**

这里的“通过”不是声称世界从此数学上没有任何限制。有限计算机必然有容量和固定物理定律。通过的含义是：

> 在“有限局部物质 + 局部能量流 + 动态连接 + 可变遗传程序 + 持续状态”这一类世界中，当前没有发现还需要把合作、攻击、群体、分工、捕食、共生、神经等高层答案作为引擎类型写进去的必要性。

---

## Gate 1：必要性 —— PASS

每个新 primitive 都对应当前代码里一个可以形式化指出的不可表达性。

### P1 物质守恒

当前只有能量/资源，没有“身体物质”循环。

没有 P1：

```text
死亡结构 -> 不能成为可再利用构造材料
```

所以结构拆解、尸体回收、物质竞争没有统一账本。

### P2 接触力学

当前粒子可以相互穿透，空间邻近没有机械后果。

没有 P2：包围、推挤、承压结构、撞击破坏都不可表达。

### P3 bond

当前 `E=∅`，不存在持久图边。

没有 P3：一般连接拓扑、内部运输网络、稳定多体结构不可表达。

### P4 bond-local flux/signal

只有 bond 而 bond 不传递任何量，只能得到静态粘连团块。

没有 P4：连接结构不能形成内部资源耦合和跨节点因果耦合。

### P5 construction 替代 divide

当前 reproduction operator 固定在单粒子。

没有 P5：复制单位无法脱离粒子槽位。

### P6 local multi-template copying

如果新 unit 永远只有 builder 一个模板，则 heredity 的父体仍被固定成单粒子。

没有 P6：多单元结构可以物理连接，但遗传闭包仍然退回单体。

### P7 同时打开 M3/M4 状态自由度

如果连接/构造存在但程序、内部状态、外部持久状态被关闭，结构只能形成机械组合，不能形成开放控制闭环。

因此 P1-P7 都有独立必要性，不是为了模仿已知生物而堆功能。

---

## Gate 2：层级 —— PASS

逐项检查“世界允许什么”还是“生命应该怎么做”：

```text
自由物质        -> 世界里存在可构造材料
软排斥          -> 世界物体不能无代价穿透
bond            -> 局部物质之间允许持久物理连接
bond flux       -> 已连接物质之间允许守恒交换
construction    -> 自由物质允许被局部重组为 active unit
copy noise      -> 信息复制不是完美过程
persistent state-> 局部状态可以跨时间存在
```

没有任何一项规定：

```text
低资源时休眠
同类时合作
敌人时攻击
群体中心分化
形成神经元
复制整个群体
```

所以 primitive 层级合格。

---

## Gate 3：中立性 —— PASS

引擎不包含 species、group、fitness、predator、cooperator、neuron 等身份。

同一个 bond energy flux 方程可以被观察成：

- 供养；
- 抢夺；
- 寄生；
- 共生；
- 内部运输。

同一个 contact mechanics 可以被观察成：

- 防御；
- 撞击；
- 形态维持；
- 推挤竞争。

同一个 construction 可以成为：

- 单体式复制；
- 生长一个附属部件；
- 修复；
- 群体复制的一步；
- 构造临时结构。

物理原语没有偏好这些解释中的任何一个。

---

## Gate 4：组合性 —— PASS

### 4.1 结构组合

任何有限连通图都有生成树。

有局部构造 + 局部 bond 后：

1. 沿生成树逐节点构造；
2. 每个新节点与已有节点建立一条局部 bond；
3. 所有节点存在后补剩余边。

所以任意有限、可在当前空间分辨率中实现的连接图都在表达空间内。

### 4.2 计算组合

M5 每增加一个 genome instruction，同时增加：

```text
一个 reaction
一个 scratch 位置
一个 persistent state 位置
```

每增加一个 unit，又增加一整套这些状态，并可通过 bond signal 耦合。

因此控制状态维数不是固定常数，而至少按：

```text
Σ_i genome_len_i
```

增长。

### 4.3 时间组合

nascent construction 每步只复制有限 word，因此长程序不能瞬时出现；结构构造本身也是时间序列，可被中断、竞争和选择影响。

---

## Gate 5：遗传性 —— PASS

active unit 的 reaction sequence 是持久、可复制信息。

构造时模板集合来自 builder + bonded local sources；所以 heredity 只沿实际局部物理关系传播。

复制产生：

- point error；
- insertion；
- deletion；
- duplication；
- 多模板片段来源。

这使结构中不同 unit 可以长期保留不同程序，也允许同一结构构造具有不同模板组合的新 unit。

### 边界

第一版**不声称已有 active unit 可以直接改写自己的 heritable sequence**。因此不能把 M5 第一版描述成任意水平基因转移系统。

但 group-level heredity 不需要这个能力才能表达：结构可构造含多来源 genome 的新 unit，并把这些 unit 纳入后继结构。

---

## Gate 6：守恒与成本 —— PASS（设计层）

工程实现必须通过数值审计后才算实现通过。

### 物质

active 和 nascent 都占一个 `m0`：

```text
M_total = sum free_matter + m0*(N_active + N_nascent)
```

construction start：

```text
free_matter -= m0
N_nascent += 1
```

construction abort：

```text
free_matter += m0
N_nascent -= 1
```

active death：

```text
free_matter += m0
N_active -= 1
```

理论上严格守恒。

### 能量

能量账本中的储能必须同时包含 active 与 nascent；nascent 已经真实占用物质并持有构造时投入的 seed energy，不能把它排除在账本外：

```text
E_stored = sum_active e_i + sum_nascent e_i
```

所有新增作用都有显式非负耗散项：

```text
C_exec >= 0
C_copy >= 0
C_bond_create >= 0
C_bond_maintain >= 0
C_move/mechanical >= 0
C_substrate_write >= 0
C_state_write >= 0
transfer_loss >= 0
```

bond transfer 只重新分配已有能量，并扣显式 loss。

没有 kill reward、group reward 或构造奖励。

### 时间

长度 L 至少需要：

```text
ceil(L / copy_bandwidth_words)
```

步才能完成复制。

因此复杂遗传信息同时支付能量和时间。

---

## Gate 7：局部性 —— PASS

所有因果边界：

```text
环境读取 -> 当前格/局部梯度
接触 -> rho_contact
bond 建立 -> bond_radius
bond signal/flux -> 已存在 bond
模板 -> builder + bonded local sources
construction -> construction_radius
```

没有全局 nearest enemy、cluster center、species lookup 或 global fitness。

observer 可以全局分析，但结果不写回 engine。

---

## Gate 8：自引用 / 闭环 —— PASS

需要的不是“程序能读取自己的源代码”这种字面 self-reference，而是 evolved structure 能改变未来构造与响应的因果闭环。

M5 中：

```text
genome
 -> reaction outputs
 -> movement/bond/build/template weight/state
 -> 改变局部结构和模板集合
 -> 改变下一步输入
 -> 改变哪些 genome 被复制到后续 unit
```

所以遗传结构能通过物理行为影响自己的后续传播条件，而不需要 engine 修改规则。

这满足进化闭包。

---

## Gate 9：实践上的无固定维度上限 —— PASS

物理语义不依赖：

```text
MAX_UNITS
MAX_BONDS
MAX_GENOME_INSTRUCTIONS
```

这些只是预分配容量。

复杂度可随资源增加：

```text
更多 matter -> 更多 units
更多 units -> 更多 bond / 分布式状态
更长 genome -> 更多 reaction / scratch / persistent state
```

因此不像旧 `g in R^5` 那样存在固定遗传维数。

### 必须执行的容量规则

正式结果若持续碰到任一工程上限，实验判为 capacity-censored，不得解释成自然稳定态。

---

## Gate 10：观察者分离 —— PASS

engine 只知道：

```text
unit
field
bond
energy
matter
reaction sequence
local state
```

observer 才可以计算：

```text
connected component
candidate organism boundary
lineage similarity
energy-flow closure
division of labor
predation
cooperation
parasitism
learning-like history dependence
```

observer 输出永远不能成为 engine 输入。

---

# 11. 用户列出的现象是否需要再加专用功能

## 突变 / 进化

不需要。真实复制事件自带复制误差；差异化存活和构造数量产生选择。

## 合作 / 分工

不需要。连接结构允许能量和信号耦合；不同 unit 可有不同 genome/state。

## 同种/同源内部对抗

不需要。engine 没有“同种保护”。任何局部 unit 都服从相同碰撞/flux/资源规则。

## 群体活着才有资格复制

不需要 group eligibility。只有仍在执行、仍有能量和构造能力的真实结构才能完成 nascent construction。

## 连接组合

由 bond 图直接覆盖。

## 弱肉强食 / 捕食 / 寄生

不需要奖励。能量可经 bond 形成净流；结构死亡释放稀缺 matter。谁最终获益由局部位置决定。

## 共生

不需要。双向/互补 flux 能提高双方持久性即可自然被选择。

## 群体复制

不需要 group.divide。构造出另一连通结构后断开即可被 observer 判定。

## 网络计算 / 神经样结构

不需要 neuron 类型。多 unit persistent state + nonlinear reaction + bond signal 已允许状态递归传播。

结论：**用户列出的这些高层能力没有证明需要新增同名 primitive。**

---

# 12. 初始祖先门禁

M5 不能要求完全随机 reaction sequence 在一次运行中同时发现摄取、运动、构造和复制闭环；那是在用“初始条件过难”测试运气，而不是测试开放性。

同时也不能继续让旧 Stage1 `w/u/theta` 在 engine 里做隐藏生命策略。

因此 M5 的初始条件采用：

> 把当前已经能维持基本生态的祖先行为，显式翻译成一段普通 reaction-word-v2 genome。

它只是 `t=0` 的 ancestral program，必须满足：

1. 和所有未来 genome 使用完全相同的编码和执行器；
2. 可以发生同样的插入/删除/重复/点突变；
3. 不享有任何隐藏动作、隐藏分裂或隐藏资源优先权；
4. 一旦正式世界开始，旧 `w/u/theta/sigma` 不参与 M5 动力学；
5. observer 必须能完整显示这段祖先 genome，没有“引擎里看不见的本能”。

这属于初始训练/祖先状态，不属于世界定律。

---

# 13. 最终理论结论

理论门禁通过的理由不是“我们列的功能很多”，而是：

1. **结构维度开放**：unit/bond 可增长；
2. **遗传维度开放**：reaction sequence 可增长；
3. **内部动力学维度开放**：persistent/scratch 随 genome 增长；
4. **复制单位开放**：不再有 engine-level single-particle divide；
5. **资源关系开放**：同一个守恒 flux 可产生正/负相互作用；
6. **身份开放**：group/species/organism 都不进入动力学；
7. **复杂度有真实代价**：matter、energy、time 都收费。

因此接下来正确的工程目标是一次性实现 P1-P7，然后统一验收，而不是继续按生物学名词加功能。
