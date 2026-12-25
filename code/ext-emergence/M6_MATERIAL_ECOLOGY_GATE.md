# M6 现实物质生态门禁：从“可组合”升级到“可生长、可吞噬、可融合、可进化到”

日期：2026-11-01  
状态：理论审计草案；**在本门禁冻结前禁止写 M6 正式机制代码，禁止用“看起来像合作/捕食”反调规则。**

前置：M5 已证明开放 genome、持续状态、局部构造、动态 bond、多模板复制、物质守恒可以在同一引擎中闭合；但正式 Phase A 与实时观察暴露出一个新的理论漏洞：**“表达空间存在”并不等于“有限人口/有限代数中可达”，更不等于“到达后存在真实生态收益”。**

---

## 0. 本阶段纠正的核心错误

M5 的理论门禁主要回答：

> 某种结构/行为是否在物理上可表达？

M6 必须同时回答三个问题：

1. **Expressibility / 可表达性**：世界物理是否允许该过程存在？
2. **Reachability / 可达性**：从一个可活祖先出发，普通复制误差和重组在本项目实际人口/代数尺度内是否有非忽略概率到达相关低层通道？
3. **Ecological closure / 生态闭环**：一旦该低层过程出现，它是否能通过守恒的物质/能量流改变生存与后代，而不是一个昂贵但没有任何物理收益的装饰动作？

只有三者同时成立，才有资格期待长期进化自己长出合作、捕食、分工、共生、融合或更高层结构。

**禁止把“合作、捕食、分工、物种、群体、器官、神经”等词写进动力学判定。**

---

# 1. M5 为什么“能表达”却几乎长不出新层次

## 1.1 身体物质仍然是固定 1 量子

当前每个 ACTIVE/NASCENT 单元固定占 1 个物质量子：

```text
m_i = 1
```

因此不存在：

```text
摄入物质 -> 身体变大 -> 储存更多物质 -> 从自身身体分出新身体
```

现在的 reproduction 更接近：

```text
附近自由物质 + builder 能量 -> 在旁边 3D 打印一个新 unit
```

这不是现实生命的“生长后裂殖/出芽”。

## 1.2 死者的剩余能量直接消散，身体没有营养价值闭环

当前死亡：

```text
body matter -> free_matter
remaining stored energy -> dissipated
```

所以即使 A 通过接触让 B 死亡：

- A 不会自然获得 B 的储能；
- B 的身体物质只是回到公共池；
- 捕食者不能通过“吃掉对方”形成直接物质+能量收益。

因此“捕食”在生态上缺少闭环。

## 1.3 接触只有排斥/被动压缩损伤，没有通用界面物质流

当前接触可以：

- 排斥；
- 读表面信号；
- 因压缩产生少量损伤。

但不能：

- 从另一身体抽取物质；
- 主动向另一身体注入/释放物质；
- 让两个接触身体形成共享物质界面；
- 把对方身体拆成自己可利用的局部库存。

因此包围、追逐即使出现，也很难成为真正的 trophic interaction。

## 1.4 bond 只传能量/信号，不传身体物质

当前 bond 是：

```text
弹簧 + 标量信号 + 有损能量流
```

它可以表达“拉在一起”，但不能表达：

- 组织内部物质运输；
- 多节点共同供给一个生长点；
- 一个结构把自己的身体物质重排到另一个位置；
- 真正的融合/分离。

所以连接结构很难从“拉绳子的点”升级成一个物质共同体。

## 1.5 单一万能资源削弱了互补和分工的选择压力

当前所有 unit 面对同一个 universal free-energy resource，大家都能用同一种方式直接摄取。

若：

```text
所有个体都能独立吃同一种资源
```

那么“交换不同代谢产物”“一个负责 A、另一个负责 B”的收益空间非常小。

真实生态复杂性高度依赖：

- 多种物质；
- 不同化学势；
- 局部转换；
- 废物可成为他者原料；
- 空间异质性。

M6 必须提供这种低层化学空间，但**不能写已知代谢通路**。

## 1.6 可达性不足：祖先没有 bond 输出，而相关新通道在有限复制数内极稀少

当前祖先只有：

```text
资源摄取
资源梯度移动 X/Y
构造投入
构造偏移 X
模板权重
```

没有 bond affinity、bond energy potential、surface signal 等输出。

而 M5 的随机 instruction insertion 很稀少，point error 又是 64-bit 中随机单 bit，因此“从已有 instruction 变成一个恰好有用的新 destination”的期望事件数在几千次出生内很低。

因此：

> “代码里存在某个 destination”不能再当成“进化上可达”。

---

# 2. M6 的统一对象：可变物质量的局部身体 compartment

M6 仍不定义 organism/species/group。

每个 primitive body slot `i` 至少拥有：

```text
位置 r_i
速度 v_i
身体物质量 m_i >= 0
储能 e_i >= 0
多类内部物质库存 q_i[k]
可变长 hereditary reaction sequence g_i
随 g_i 增长的 persistent state s_i
局部表面输出/界面势
```

物理 phase 只允许：

```text
EMPTY      空槽
ACTIVE     可执行 hereditary reaction 的身体
NASCENT    正在复制 hereditary material / 接收身体物质的未完成 compartment
INERT      不再执行程序、但仍真实占有物质的惰性身体/残骸
```

`m_i=0` 才表示槽位真正为空。**ACTIVE 失活不允许直接把 slot 清空。**

身体几何尺度只由物理质量决定。在 2D：

```text
radius_i = r0 * sqrt(m_i / m0)
```

这不是“长大规则”，只是面积与物质量的几何关系。

因此：

```text
吸收物质 -> m_i 增加 -> 身体自然变大
失去物质 -> m_i 减少 -> 身体自然变小
```

---

# 3. 一次性必须同时具备的 M6 原语

以下原语是一个原子科学门禁。工程可以分提交，但**全部通过前不得开始 M6 正式长期进化。**

## P1. 可变身体物质量 + 精确物质守恒

定义自由物质场 `M_free(x,k)` 和身体内部物质 `q_i[k]`。这里的 `k` 是**同一守恒物质的离散化学状态**，不是互不转化的不同元素。

总物质量：

```text
M_total = sum_k (sum_x M_free(x,k) + sum_i q_i[k] + sum_nascent q_n[k])
```

除明确边界注入/移除外：

```text
Delta M_total = 0
```

化学转换只允许把同一物质量从状态 `a` 搬到状态 `b`：

```text
q[a] -= dm
q[b] += dm
```

因此单个状态的存量可以变化，但总物质量不能变化。

身体总质量：

```text
m_i = sum_k q_i[k]
```

所有生长、死亡、捕获、融合、分离都只能重排这些量，不能创建/删除身体物质。

## P2. 多物质、统一化学势，而不是“食物类型”

世界提供小而固定的 primitive substance states `k=0..K-1`。

每个状态只有世界物理属性，例如固定 chemical potential `epsilon_k`，没有名字“糖/氧/毒素”。

M6 第一版采用最小但非退化的 **4 级等质量能态梯**：

```text
S0 <-> S1 <-> S2 <-> S3
epsilon0 > epsilon1 > epsilon2 > epsilon3
```

只允许相邻状态转换。理由不是模拟某条已知代谢通路，而是避免一个 instruction 直接把最高势能态跳到最低势能态，使多步化学、部分转化、废物再利用和路径长度成本在物理上真实存在。4 级是能同时提供至少 3 个连续转化阶段的最小小整数。

环境能量输入只做一件事：在预注册的空间区域/速率下把低势能状态泵回高势能状态，并把对应的 chemical-potential increase 记为外部能量注入。它不识别任何生命或群体。

程序可通过通用低层动作：

```text
transport(k): 外界 <-> 内部库存
convert(k <-> k+1): 内部物质相邻能态转换
```

转换满足物质守恒，并按：

```text
Delta E_work = epsilon_a - epsilon_b - explicit_loss
```

若 `Delta E_work > 0`，差值进入 body 的可用 work reservoir；若为负，则必须从该 reservoir 支付。完整能量账本同时包含：

```text
E_total = sum_body work_energy
        + sum_free/body chemical_mass[k] * epsilon_k
        + transient_detrital_energy
```

环境泵是唯一预注册的持续外部能量输入之一。

因此同一套 primitive chemistry 可产生：

- 自养式直接摄取；
- 废物利用；
- 交叉喂养；
- 代谢分工；
- 寄生；
- 多级营养关系。

引擎不识别这些解释。

## P3. 身体生长/缩小是物质流，不是 reproduction opcode

程序只控制局部 transport/catalysis 和身体物质保留/释放。

若某 body 长期净吸收：

```text
m_i(t+1) > m_i(t)
```

它自然变大。

没有：

```text
if energy > theta: grow
```

也没有固定“成年体积”。

## P4. construction 改成从已有身体/结构分配物质

M5 的 nascent + finite-bandwidth copy 保留，但构造新 compartment 的物质来源改为显式供体：

```text
builder / bonded neighborhood internal matter
        -> nascent matter
```

而不是优先从脚下公共 free_matter 无条件取 1 量子。

construction start 本身也不能创建“零质量幽灵”。当一个空槽被转成 NASCENT 时，builder 必须立刻从自己的内部库存按当前组成比例转移一个固定的**最小 seed mass**：

```text
builder matter -= seed_mass
nascent matter += seed_mass
```

这一步逐状态守恒；若 builder 连 seed mass 都付不起，construction 不开始。随后更多身体物质只能通过显式的 `build matter allocation` 或通用 junction/material flux 进入 NASCENT。

如果 builder 在 hereditary copy 完成前失效，未完成 NASCENT **不退款、不消失**，而是转成 INERT，保留已经得到的身体物质、部分 hereditary payload 和剩余能量，之后按普通残骸物理处理。

单个 body 若先长大，再把自身部分物质分配给 nascent，观察者会看到：

```text
独立生长 -> 出芽/裂殖 -> 两个 body
```

若多个 bonded body 向同一个 nascent 供物质，观察者会看到群体共同构造。

引擎只有“局部守恒物质流 + nascent 信息复制”，没有 reproduction unit 标签。

## P5. 通用接触界面物质流

两个身体接触时，程序各自输出无语义的 surface material potential `mu_i[k]` 与 permeability `p_i[k]`。

局部通量采用反对称形式，例如：

```text
J_ij[k] = clamp(K * interface(i,j) * P_ij[k] * (mu_i[k]-mu_j[k]), -Jmax, Jmax)
J_ji[k] = -J_ij[k]
```

物质严格守恒。

同一公式可以表现为：

- 互相交换；
- 一方长期抽走另一方物质；
- 接触供养；
- 寄生；
- 捕食；
- 组织内部传质。

**禁止 attack/eat/feed opcode。**

## P6. ACTIVE -> INERT：死亡先留下真实残骸，物质/能量再按局部物理回收

身体储能不能在死亡瞬间全部凭空消失，身体物质也不能瞬间“传送”进公共 field。

当 ACTIVE 因 work energy 耗尽、身体质量低于最低可执行结构量、或结构完整性丢失时，只发生：

```text
ACTIVE -> INERT
```

INERT：

- 不执行 genome；
- 不主动移动/构造；
- 保留位置、内部各物质状态与剩余 work energy；
- 默认界面 barrier 随时间被动衰减；
- 仍可被 ACTIVE 的通用接触物质流抽取；
- 也会按固定被动 leakage 把物质逐渐释放到局部 free-matter field。

只有实际 leakage/抽取发生时，身体的各化学状态物质才逐量离开 INERT；剩余 work reservoir 可以逐量泄漏到一个**只由身体泄漏产生、会自然耗散、不会被环境持续再生**的局部 transient detrital-energy pool，并扣明确耗散：

```text
E_before = body_energy
E_after = local_detrital_energy + explicit_dissipation
```

因此拆解一个高能身体可以改变附近可利用能量，但不是 kill reward；收益来自真实残骸中原本存在的物质/能量。若没人抽取，残骸才按被动 leakage/耗散逐渐回到环境。长期生态的持续自由能仍来自化学态环境泵，而不是尸体奖励。

## P7. 主动表面破坏仍是通用物理功，不是攻击

程序可以在接触界面投入能量产生 surface work `W_surface >= 0`。

它只改变：

- 界面屏障；
- 物质泄漏率；
- 结构损伤/断裂概率。

所有投入显式收费。

同一动作可以被利用为：

- 打开自身交换通道；
- 拆解残骸；
- 侵入另一 body；
- 融合；
- 自身分离/重塑。

引擎不读取双方身份。

## P8. bond 同时允许能量、信号、物质通量

M5 bond 力学保留，但 bond transport 扩展到：

```text
energy flux
signal coupling
matter flux[k]
```

全部局部、守恒、有显式损耗。

这样连接结构才可能成为真正的内部运输网络，而不是只“粘在一起”。

## P8b. 所有有质量 compartment 产生无身份短程 body-presence field

为了避免“另一个身体只有撞上才存在于感知中”，世界从所有 `ACTIVE/NASCENT/INERT` 的身体质量导出一个只读短程场：

```text
B(x) = local_kernel_sum_i mass_i
```

并提供：

```text
B_local
grad_x B
grad_y B
```

它不包含 PID/species/genome/phase 标签；INERT 残骸同样贡献质量场。它可以理解为在当前分辨率下把不可避免的热、气味、机械扰动等统一抽象成“附近有物质身体”。

同一个梯度可被 genome 用于接近、逃离、聚集、找残骸或追踪其他身体；世界不判断用途。

## P9. 可逆界面融合/分离：连续 permeability，不引入高层 merge opcode

直接把 `body A + body B` 删除并替换成一个新对象，会迫使引擎规定“两个 hereditary sequence 谁保留/怎样拼接”，这会重新引入高层答案。

M6 改用更低层的连续界面：两个接触 body 可以形成一个 junction，junction 拥有：

```text
mechanical coupling strength
interface barrier h_ij in [0,1]
matter permeability[k]
energy permeability
hereditary-fragment permeability
```

junction 的形成不能沿用 M5 的“双方 affinity 都必须 >0”。那会把一侧新能力变成“两边同时突变”的平方概率门槛，也无法表达单边附着。M6 只使用双方连续表面物理量，例如：

```text
attach_drive_ij = affinity_i + affinity_j + surface_work_i + surface_work_j
                  - barrier_i - barrier_j
```

超过固定物理阈值且距离满足时才建立 junction。于是：

- 两侧都愿意可以低成本附着；
- 一侧强烈投入也可以克服另一侧较低防御而附着；
- 另一侧可通过负 affinity / barrier / 机械逃离抵抗；
- 引擎不判断“同意、寄生、攻击、同种”。

建立、维持、提高 barrier 与 surface work 都必须进入显式能量账本。

当 barrier 很低、permeability 很高时：

- 两侧物质可以快速重排；
- work energy 可以交换；
- hereditary fragment 可以有限带宽穿越；
- 两侧仍各自保留原 hereditary sequence，不发生“选一个赢家”。

在这个分辨率下，观察者可以把长期低 barrier、强物质交换、机械连续的 pair/cluster 标注为“融合体/合胞体候选”。

反方向只需提高 barrier、降低 permeability 并最终断开 junction，即得到分离。

因此引擎没有 `fuse()` / `mate()` / `merge_genome()`，只有可逆局部界面物理。

## P10. 已存在 body 之间允许通用 hereditary fragment transfer

M5 多模板 heredity 只有“新建 body 时”才能混合来源，导致 active body 之间没有真实水平信息交换。

M6 允许在高通透接触/bond 上，以有限带宽、显式能量成本复制 hereditary fragment：

```text
source sequence fragment -> receiver sequence insertion/replacement
```

必须使用与普通复制相同的 copy error 物理；不能直接按“有益基因”选择。

这使融合、病毒式寄生、水平转移、共生整合在物理上可达，但引擎不定义这些类别。fragment transfer 不要求 junction 一定达到“融合”观察阈值；只取决于局部 hereditary permeability 与复制成本。

## P11. Mutation neighborhood 必须经过“可达性审计”

M6 不再只检查“codec 能编码某 destination”。

正式 mutation operator 必须预注册，并在**无选择 neutral copy test**中满足：

- 每个已开放 source/destination 在有限复制预算内都能由普通 mutation 产生；
- 结构 mutation（insert/delete/duplicate/recombine）均有非零且可测事件率；
- 不得因 undefined opcode 占据绝大多数随机插入而让新 primitive 实际不可达；
- 不根据哪个行为“看起来聪明”调 mutation rate。

随机插入允许生成**语法有效但语义随机**的 reaction，而不是大量生成未连接 opcode；这只改变可达性，不规定行为策略。

## P12. 初始种群必须有站立遗传变异，但不能预写生态答案

现实种群不是无限精确克隆后再等一次极稀有 bit flip。

M6 初始条件允许：

```text
共同最小 viable core + 小幅语法有效随机变异云
```

禁止人为加入：

- 合作 genome；
- predator genome；
- fusion genome；
- 分工模板。

初始多样性只保证所有低层 primitive 有正常的突变供给，不给出组合策略。

---

# 4. 三层理论门禁

## Gate A：可表达性

必须用最小人工状态证明以下过程可由同一物理实现：

1. 单 body 吸收物质后半径增大；
2. 单 body 用自身物质建立 nascent 并完成复制，形成两个 body；
3. 接触 pair 可发生双向或单向物质流；
4. 一 body 的物质可因界面流降到解体，另一方/环境获得守恒物质；
5. bond 网络可跨多节点运输物质和能量；
6. 两 body 的界面 barrier 可连续降到高通透状态，同时双方 hereditary 来源都保留；
7. 高通透 junction 可再次关闭并分离；
8. hereditary fragment 可局部跨界面复制。
9. ACTIVE 失活后必须先变成有质量 INERT，不能瞬间消失；
10. body-presence gradient 能指向附近任意有质量 compartment，但不能泄露身份。

这些是机制可达测试，不叫合作/捕食/交配。

## Gate B：可达性

在不运行选择的 mutation-only test 中：

- 从 viable ancestor 出发；
- 固定 copy 数量 N；
- 统计所有低层 destination/source 的首次出现时间与覆盖率；
- 预注册通过标准后再看结果。

如果某 primitive 在 N 次复制内理论期望出现次数远低于 1，则**先判编码/突变设计失败**，不能靠跑几百万步赌博。

## Gate C：生态闭环

对每个 primitive 做守恒式 causal test：

- growth 必须从外界/邻居减少等量物质；
- predation-like material drain 必须让 donor 少、receiver/环境多，不能 kill reward；
- fusion 前后总物质/总 hereditary material 可审计；
- bond transport 只重排；
- chemistry conversion 的能量来自 chemical potential difference 或显式输入；
- 所有主动 surface work 显式耗能。

只有闭环通过，长期世界里出现的结构才有真实选择意义。

---

# 5. 观察者层允许的标签，引擎层禁止

观察器以后可以根据实际因果统计标注：

```text
生长
裂殖/出芽
融合
分离
捕食样事件
寄生样事件
互惠交换
连通群体
分工候选
水平遗传转移
```

但这些标签必须由观察器根据物质/能量/拓扑变化事后计算，**禁止回写引擎，禁止进入 fitness。**

---

# 6. M6 的结论边界

即使 M6 全部实现并通过，也只允许说：

> 世界已经具有现实生命生态所需的更完整物质闭环、增长/裂解/融合拓扑、通用化学和可达遗传变化，因此合作、捕食、融合、分工等不再因底层缺口而被结构性禁止。

仍然不允许说：

- 已经出现合作；
- 已经出现捕食；
- 已经出现多细胞生命；
- 已经出现智能。

这些必须由长期因果证据决定。

---

# 7. 实现纪律

1. M5 保持冻结，M6 独立分支实现；
2. 不在旧 M5 上继续打行为补丁；
3. M6 所有 primitive 先统一冻结接口/账本，再分工程实现；
4. 每个工程阶段只验机制，不看“有没有变聪明”；
5. 全部 P1-P12 同时通过后，才开正式长期进化；
6. 任何参数扫描只按守恒、稳定性、可达性和工程容量晋级，禁止按“看起来更像合作/捕食”选参数。
