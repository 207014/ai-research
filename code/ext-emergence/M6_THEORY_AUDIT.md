# M6 理论审计：现实物质生态是否同时满足可表达、可达、生态闭环

日期：2026-11-01  
对象：`M6_MATERIAL_ECOLOGY_GATE.md` + `M6_REACTION_WORD_V3.md`  
状态：**冻结前最终审计。**

---

# 0. 结论

**M6 理论门禁通过，可以冻结后进入工程实现。**

这里的“通过”只表示：

> 当前没有发现还必须把“合作、捕食、狩猎、融合、分工、群体、物种”等高层答案编码进引擎，才能让这些现象在有限进化尺度内具有真实的物质/能量因果收益。

M6 与 M5 最大的理论差别不是“又多了几个动作”，而是把验收从单纯的：

```text
能否表示？
```

升级为同时满足：

```text
能否表示？
能否在有限突变尺度内到达？
到达后是否真的改变守恒物质/能量/遗传因果？
```

M6 通过理论审计 **12/12**。工程实现仍必须逐项做数值守恒、确定性、checkpoint、observer 和历史回归，理论通过不等于实现已经通过。

---

# Gate 1：层级中立性 —— PASS

M6 engine 的 primitive 是：

```text
可变身体物质量
4 级等质量化学能态
局部 transport / conversion
局部接触力学
连续界面 barrier / surface work
junction
junction 上的物质/能量/信号流
有限带宽 construction / heredity copy
有限带宽 hereditary fragment copy
短程 body-presence field
持续内部状态 / 持久世界状态
```

它们回答的是“世界允许哪些局部物理过程”，而不是“生命应该做什么”。

禁止 engine condition：

```text
if same_species: cooperate
if prey: attack
if group_alive: reproduce
if partner: fuse
if center_of_colony: specialize
```

同一 `material flux` 可以被观察为供养、寄生、捕食、组织运输或废物交换；同一 junction 可以被观察为黏附、融合样界面、寄生附着或机械组织连接。

---

# Gate 2：身体生长与独立裂殖的物质闭环 —— PASS

M5 每 body 固定 1 matter quantum，因此没有真实生长。

M6 定义：

```text
Q_i = sum_k q_i[k]
mass_i = Q_i / MASS_SCALE
radius_i = r0 * sqrt(max(mass_i, mass_floor))
```

外界吸收同状态物质：

```text
M_free[x,k] -= dm
q_i[k]       += dm
```

所以：

```text
Delta M_total = 0
Delta mass_i = +dm
```

身体确实变大，不是视觉缩放。

construction start：

```text
builder q[k] -= seed_q[k]
nascent q[k] += seed_q[k]
```

后续 allocation 继续从 builder/连接结构真实转移物质；没有“公共池凭空出生”。

因此单 body 可以完成：

```text
环境取物 -> 身体增大 -> 分出 seed mass -> 有限带宽复制 heredity
-> 继续供给 nascent mass -> 新 ACTIVE
```

观察者可以叫它生长/出芽/裂殖；engine 没有 `DIVIDE`。

失败 construction 也闭环：NASCENT -> INERT，物质仍在世界里，不退款传送。

---

# Gate 3：捕食/食腐/寄生的真实收益闭环 —— PASS

M6 不存在 kill reward。

两个接触 compartment 的物质变化只来自反对称通量：

```text
J_ij[k] = -J_ji[k]
```

实际更新受 donor inventory 限制，因此任意一步：

```text
Delta(q_i[k] + q_j[k]) = 0
```

若长期 `i -> j` 净流导致 i 低于可执行质量，i 只能：

```text
ACTIVE -> INERT
```

其余物质仍在 carcass 中。j 继续获得物质，必须靠同一 contact/junction flux；没有“死亡事件奖励”。

INERT 的被动 leakage 也是：

```text
q_inert[k] -= dm
M_free[x,k] += dm
```

所以食腐者、接触抽取者、附近其他生命可能获得收益，但收益来自原本存在的身体物质。

这使“杀死/拆解另一个身体”第一次拥有真实生态价值，而没有预设 predator/prey 身份。

---

# Gate 4：化学自由能账本无正能闭环 —— PASS

M6 使用 4 个等质量状态：

```text
S0 <-> S1 <-> S2 <-> S3
epsilon0 > epsilon1 > epsilon2 > epsilon3
```

完整可存储能量定义：

```text
E = sum_i E_work_i
  + sum_{x,k} M_free[x,k] * epsilon_k
  + sum_{i,k} q_i[k] * epsilon_k
  + sum_x E_detrital[x]
```

## 4.1 downhill conversion

`Sa -> Sb` 且 `epsilon_a > epsilon_b`：

```text
chemical energy change = -dm*(epsilon_a-epsilon_b)
work gain = +dm*(epsilon_a-epsilon_b) - loss
```

所以：

```text
Delta E = -loss <= 0
```

## 4.2 uphill conversion

反向必须从 work reservoir 支付：

```text
work cost = dm*(epsilon_a-epsilon_b) + loss
chemical gain = dm*(epsilon_a-epsilon_b)
Delta E = -loss <= 0
```

## 4.3 closed chemical cycle

任何闭合状态循环所有 chemical-potential 差望远镜消去，只剩各步损耗：

```text
Delta E_cycle = -sum losses <= 0
```

因此无环境泵时不能靠来回转换永动。

## 4.4 environmental pump

环境泵做 `lower-potential -> higher-potential` 时，增加的 chemical energy 明确记为：

```text
E_external_injection = dm*(epsilon_high-epsilon_low) + pump_loss
```

它是身份无关的世界外部能量源，不读取生命状态。

所以长期生态能量最终可追溯到环境泵，而不是隐式 reward。

---

# Gate 5：detrital energy 无重复领取 —— PASS（设计条件已冻结）

ACTIVE/NASCENT/INERT 的 `work_energy` 都必须进入总账。

失活不瞬间创造 detrital energy；只有实际 leakage 时发生：

```text
body work -= dE
E_detrital[x] += eta_leak*dE
explicit_dissipation += (1-eta_leak)*dE
0 <= eta_leak <= 1
```

ACTIVE uptake：

```text
E_detrital[x] -= dE
body work += eta_uptake*dE
explicit_dissipation += (1-eta_uptake)*dE + uptake_cost
0 <= eta_uptake <= 1
```

同一单位 detrital energy 被从 field 扣掉后才可进入 body，因此不可重复领取。detrital field 还有身份无关的自然耗散：

```text
E_detrital(t+1) = decay * E_detrital(t), 0 <= decay < 1
```

它不能成为新的持续能量源。

---

# Gate 6：junction 不是“合作开关”，且单边表型可达 —— PASS

M5 要两端同时正 affinity 才建 bond，导致新能力需要两侧同时具备，形成平方概率瓶颈。

M6 用连续局部表面量：

```text
attach_drive = affinity_i + affinity_j
             + surface_work_i + surface_work_j
             - barrier_i - barrier_j
```

超过固定物理阈值且距离合格才建立 junction。

这意味着：

- 双方正 affinity：可低成本附着；
- 一方强 affinity/surface work：可单边主动附着；
- 另一方负 affinity/barrier：可抵抗；
- 双方都不投入：不会凭空附着。

所有 affinity/barrier/surface-work 的实现成本必须显式收取；没有身份或关系标签。

因此它既不编码 cooperation，也不要求合作表型先存在才能形成连接。

---

# Gate 7：融合/组合不需要 merge/mate opcode —— PASS

直接 `A+B -> C` 会迫使 engine 决定 genome C 是谁的，违反“只造世界”。

M6 保留两个 compartment 的 hereditary sequence，只让 junction 的：

```text
interface barrier ↓
matter permeability ↑
energy permeability ↑
hereditary permeability ↑
mechanical coupling ↑
```

连续变化。

当 barrier 足够低时，接触 repulsion 在**该共享界面**必须按 permeability 连续减弱，使两体可以形成机械连续/部分重叠的共同结构；不能一边叫融合，一边仍用刚性排斥把两个 body 永远隔开。

两侧可以大量传质、传能、传 hereditary fragment，但仍保留各自 genome。观察者可标记“融合样/合胞体候选”。

反向只需要 barrier 回升、permeability 下降、junction 断开即可分离。

没有高层 merge/mate 规则，也没有“两个 genome 谁赢”的特权。

---

# Gate 8：合作/分工拥有真实但非强制的物理收益空间 —— PASS

如果所有生命都直接吃同一万能 resource，合作没有足够压力。

M6 的 4 级化学状态 + genome execution/copy cost 提供如下可能性：

- 一个 body 编码更多 conversion reactions，独立完成长路径，但支付更多程序执行/复制成本；
- 多个相连 body 可以各自长期保留不同短 reaction subset；
- junction material flux 可以把中间状态传给邻居；
- 若总成本更低，选择可以保留这种结构；若不低，则不会。

engine 不给“分工奖励”，收益只可能来自：

```text
更少的总耗散 / 更快的局部物质处理 / 更低的重复程序成本 / 更好的空间资源利用
```

因此 division-of-labor 有物理收益空间，但不是强制结果。

同理，多 body 共同围住目标、共享 body-presence/扩散信号、通过 junction 维持结构后再发生物质流，在物理上可以形成 observer 所称“合作狩猎”；engine 只看到移动、局部信号、接触、junction、物质流。

---

# Gate 9：短程 body-presence 不泄露身份 —— PASS

定义：

```text
B(x) = local_kernel_sum_i mass_i
```

ACTIVE/NASCENT/INERT 一视同仁。

程序只读：

```text
B_local, grad_x B, grad_y B
```

禁止暴露：

```text
PID
species
lineage
genome similarity
ACTIVE/INERT identity bit
component id
```

因此它只是“附近有多少身体物质”的局部感知。趋近、逃离、追踪、聚集、找尸体都必须由 genome 自己解释。

kernel 支持半径必须固定且局部，不能变成全局雷达。

---

# Gate 10：遗传可达性 —— PASS

## 10.1 M5 失败原因

M5 依赖 raw bit flip / rare raw insertion。已计算：一个关键 bond destination 在约 2000 descendants 中期望命中远低于 1，所以 bond=0 完全符合 mutation geometry。

## 10.2 M6 valid insertion

`p_insert=0.025/offspring`，10k offspring：约 250 个语法有效新 reaction。

对 22 destinations：

```text
lambda ~= 11.36
P(any destination absent) <= 2.6e-4
```

对 26 sources：

```text
lambda ~= 9.62
P(any source absent) <= 1.73e-3
```

## 10.3 pair space 不靠暴力 insertion 覆盖

572 个 source-destination pair 不可能靠 250 个 insertion 全覆盖，因此加入无偏 channel-field remap：

```text
0.010 / copied instruction
50% remap source uniformly
50% remap destination uniformly
```

从任意合法 `(s,d)` 到任意 `(s',d')`：

```text
(s,d) -> (s',d) -> (s',d')
```

mutation graph diameter <= 2。

按 10k offspring、保守平均长度 8：

```text
80k instruction copies -> expected 800 remaps
~400 source targets, ~400 destination targets
```

字段目标缺失 union bound 分别约 `5.4e-6` 和 `2.8e-7`。

因此 M6 不要求生命靠偶然 raw-bit geometry 才能碰到新物理通道。

## 10.4 genome length 无一阶方向偏置

预注册：

```text
insert 0.025 * +1
 delete 0.035 * -1
 duplicate 0.004 * mean(+2.5)
```

期望长度漂移：

```text
0.025 - 0.035 + 0.004*2.5 = 0
```

所以 mutation law 不预设 genome 应变长或变短。

---

# Gate 11：HGT/多模板 heredity 仍是普通有限带宽复制 —— PASS

hereditary fragment transfer 只允许：

```text
source instruction fragment
-> finite-bandwidth copy
-> receiver insertion/replacement
```

约束：

- 每复制 instruction 显式耗能；
- 使用同源 point-copy error / channel remap 法则；
- source 不因复制自动删除；
- receiver 不按“有益/有害”筛选；
- capacity full 时阻止并计数，不改成其他 mutation；
- 不存在 species compatibility / mating type。

所以 HGT、病毒样寄生、融合后的遗传整合都有物理路径，但 engine 没有这些类别。

---

# Gate 12：工程上限、观察者与结论边界 —— PASS

工程可有：

```text
max_slots
max_genome_instructions
max_junctions
fixed grid / fixed-point mass resolution
```

但：

- 任何上限触发都必须有 blocked counter；
- 上限不能改变 mutation 类型；
- 上限不能吞物质/能量；
- 正式实验中若频繁触顶，该 run 判工程截断，不得解释成生态结果。

观察器可以事后计算：

```text
生长
出芽/裂殖
残骸摄取
捕食样净流
寄生样长期净流
互惠交换
融合样 junction
分离
连通结构
分工候选
HGT
```

但这些 observer label：

```text
不得写回 engine
不得进入 reward/fitness
不得决定 mutation
不得决定谁能 reproduction
```

M6 实现通过后最多只能宣称：**这些现象不再被底层物理、突变地形或收益闭环结构性禁止。** 是否实际出现必须由长期因果数据证明。

---

# 冻结前必须落实到实现测试的硬清单

1. 总物质 fixed-point 逐步严格守恒；
2. chemical + work + detrital 能量独立 f64 审计，残差仅允许数值舍入；
3. 环境 pump 注入量可独立重算；
4. body 吸收后真实增大，释放后真实缩小；
5. construction start 真实从 builder 扣 seed mass；
6. builder 失效时 unfinished NASCENT -> INERT，不退款；
7. ACTIVE -> INERT 不瞬移身体物质；
8. INERT 可被同一 contact flux 抽取并可被动泄漏；
9. 接触 pair 物质流逐状态反对称；
10. 一侧高 affinity/surface-work 足以形成 junction，另一侧 barrier 能抵抗；
11. junction 能传物质/能量/信号且守恒；
12. 高通透 junction 的共享界面 repulsion 连续减弱，可形成融合样机械连续结构；
13. hereditary fragment copy 有限带宽、有成本、有复制误差；
14. neutral 10k-copy reachability audit 达到预注册 source/destination coverage；
15. 任意合法 reaction channel pair 的 field-mutation graph distance <=2；
16. standing variation 只由正式 mutation operator 生成；
17. same-seed 全持久状态逐位确定；
18. checkpoint 对 ACTIVE/NASCENT/INERT、内部物质、junction、HGT 进度精确恢复；
19. 观察器能显示 body size、残骸、物质流、junction、construction/HGT，但不回写；
20. M1-M5 历史回归不得被 M6 破坏。
