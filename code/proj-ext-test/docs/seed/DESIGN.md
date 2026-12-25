# Lifelong Cell：最小终身细胞模型施工图 v0.4

日期：2026-11-27  
状态：CPU 单主体在线学习原型、通用输入锚、readout-only L2 与 schema 4 已实现；GPU 固定图窗口已实现对账。惊讶门控为默认关闭的已证伪候选。本文不是 通用智能、意识或人类水平能力声明。

## 1. 目标、边界与诚实定义

### 1.1 目标

造一个连续存续的单一主体：由稀疏、局部、异步到期的细胞组成，通过同一套状态递推、精确窗口信用和窗外资格迹从经历中学习。没有预训练权重、第二答案网络、回放池或固定上下文窗口。计算机负责精确信用、并行和存储；生物只作为局部、异步、稀疏、可生长的参照。

最小原型必须同时具备：

1. 连续状态：无输入时时间仍推进，状态不因窗口边界清零。
2. 在线学习：训练和使用是同一条前向经历流，不切预训练/SFT。
3. 稀疏局部结构：每个细胞只接触显式图上的输入维和递归邻居。
4. 强信用：窗内使用实际读出权重 \(V\) 的精确梯度；窗外用持久资格迹承接延迟后果。
5. 生长/凋亡：细胞依自身经验提议分裂、变异、退出；外部只提供资源和经历。
6. 多模态接口：字节流与数值传感器流共享同一递归状态。
7. 快速：CPU f64 作正确性基准，wgpu/Vulkan f32 作固定图性能后端；两种精度分开报告。
8. 可续跑：存档包含完整生命状态、RNG、时钟、图、程序基因、资格迹、缓存和未满窗磁带。

### 1.2 非目标与当前边界

- 不声称本原型已是 通用智能、意识或人类水平智能。
- 不模拟脑区、皮层、神经递质或真实细胞解剖。
- 不承诺无限显存或终身精确梯度；物理状态有限，可增长的是结构和外部持久状态。
- 不把节点数、loss、digest、测试绿或一次留出下降当作“学会”。
- 当前 GPU 后端只支持固定图窗口；分裂/凋亡由 CPU 路径执行，尚未接入 GPU 生命循环。
- 当前 CPU 窗级生长信号和能量结算仍扫描全部细胞，尚未达到完全的“计算量只随发放边增长”。
- 当前正式语料只有字节模态；传感器接口和测试存在，但完整跨模态能力尚未验收。

## 2. 旧底座审计结论

新实现不继承以下偏差，证据见 `BASELINE_AUDIT.md`：

1. CPU 梯度跨窗累积。
2. 固定随机反馈 \(B\) 被误称为精确 BPTT。
3. v16b 条件偏置衰减被实现成无条件 clamp。
4. GPU 反向少除 batch。
5. 训练块跳过末字节，测量却逐字节连续。
6. checkpoint 漏 RNG、pending、资格迹和缓存。
7. GPU 主动休眠污染吞吐数字。
8. 出生输入随机覆盖不全，导致部分输入维永远不可观测。
9. 出生偏置过大使 `tanh` 饱和，细胞退化为常量发射器。
10. 正式训练路径调用低方差偏置衰减，反而阻止字节频率拟合。

第 8–10 项由本轮训练曲线与参数统计定位，已分别通过出生覆盖不变式、非饱和出生区和停用正式路径偏置衰减修复。

## 3. 数学定义

### 3.1 记号

- \(t\in\mathbb N\)：全局事件顺序，只用于排序，不要求所有细胞同步计算。
- 细胞 \(i\)：状态 \(h_i\)、偏置 \(b_i\)、阈值 \(\theta_i\)、节律 \(\rho_i\)、相位 \(\phi_i\)、程序基因 \(g_i\)。
- 稀疏递归边 \(j\to i\)，权重 \(w_{ij}\)，资格迹 \(e_{ij}\)，入邻居集合 \(N_i\)。
- 输入接触 \(S_i\subseteq\{(m,d)\}\)，权重 \(u_{im,d}\)。
- 读出接触 \(R_o\subseteq\{1,\ldots,N\}\)，权重 \(v_{oi}\)，读出偏置 \(b_o\)。
- \(a_i(t)\in\{0,1\}\)：是否发放；\(q_i(t)=\tanh(z_i(t))\)：原始激活。

### 3.2 自主到期与状态持续

细胞 \(i\) 的相位每个事件增加 \(\omega_i=1/\rho_i\)。跨过 1 时进入到期列表，执行：

\[
z_i=b_i+\sum_{j\in N_i}w_{ij}h_j(t^-)+\sum_{(m,d)\in S_i}u_{im,d}x_{t,d}^{(m)}
\]

\[
q_i=\tanh(z_i),\qquad a_i=\mathbf 1[i=0]\lor\mathbf 1[|z_i|>\theta_i]
\]

\[
h_i(t^+)=\begin{cases}q_i,&a_i=1\\h_i(t^-),&a_i=0\end{cases}
\]

同一事件的到期细胞都读取 \(t^-\)，全部判定完成后才发布 \(h(t^+)\)。闲细胞不复制进磁带、不参与反向、状态不清零。

出生初值：

\[
\theta_i\sim U(0.02,0.2),\quad b_i\sim\pm U(\theta_i+0.05,0.4),\quad
\rho_i\in\{1,2,4,8,16\}
\]

这组初值保证首次到期时 \(|b_i|>\theta_i\)，同时把 `tanh` 留在非饱和区。阈值仍由局部发放率稳态调节。

细胞 0 是通用输入锚：`rho=1`、`phase=0`、`fire_cost=0`，覆盖全部输入维并连接全部输出；它每事件实际发放，不受阈值门控，不参与普通分裂/凋亡，阈值稳态也跳过它。其他细胞保持独立异步稀疏。锚是输入/输出器官，不含算术或语言答案。

### 3.3 出生稀疏图与输入覆盖

默认出生为 1 个细胞、1 条自环。每个细胞在每个模态随机接触 2 个不同维度；随后执行全局覆盖修补：

\[
\forall (m,d),\quad \exists i:\ (m,d)\in S_i
\]

未覆盖维度按 `dim % birth_cells` 确定目的细胞。于是 1 细胞出生时不会永久丢失 6/8 个字节位，多细胞出生时也不会因随机抽样遗漏模态维。这是可观测性不变式，不是容量上限。

每个输出接触全部出生细胞。递归边、输入接触、读出接触均由 CSR 显式保存；分裂按 CSR 索引奇偶把母体的递归/输入接触**分配**给两条谱系，不复制全部入边；自环复制为两个半权自环，读出接触复制为两个半权接触，并新增母体↔女儿的零权双向递归接触。零初值保持分裂瞬时读出不变，后续梯度可把新接触变成可学习的细胞间通路。输入锚不参与分裂/凋亡；若锚发生数值故障，只重建该细胞并以小随机尺度恢复其入射/读出通路，不永久留零。

### 3.4 读出、损失与缓存

字节位使用 logistic，数值维使用线性：

\[
p_o(t)=\sigma\!\left(b_o+\sum_{i\in R_o}v_{oi}h_i(t^+)\right),\qquad e_o=p_o-t_o
\]

\[
\ell_t=-\sum_{o\in O_{byte}}\left[t_o\log p_o+(1-t_o)\log(1-p_o)\right]
+\sum_{o\in O_{sensor}}(\hat x_o-x_o)^2
\]

CPU 持久维护未施加输出变换的 `readout_logits`。图同时保存 output-major CSR 和 `readout_by_cell` CSR。每个事件只对 `fire_ids` 增量更新：

\[
L_o(t^+)=L_o(t^-)+\sum_{i\in F_t}v_{oi}\left(q_i-h_i(t^-)\right)
\]

创建模型、参数 apply、分裂/凋亡后从当前 h 和参数重算。预测和损失只读缓存，不重扫全部读出接触。

### 3.5 稀疏磁带与窗内精确 BPTT

一个信用窗含 \(T=64\) 个事件，窗内损失 \(J_T=\sum_t\ell_t\)。每个事件只保存：

- `due_ids`：确定性到期顺序；
- `due_z`：与 `due_ids` 对齐的预激活驱动，供诊断/对账；
- `fire_ids`：实际发放细胞；
- `q`、`fired_after`：与 `fire_ids` 对齐；
- `pre_state`：去重后的 \(P_t=F_t\cup\bigcup_{i\in F_t}N_i\) 及 \(h_j(t^-)\)；
- `x`、`target`、`target_mask`、`prediction`、`readout_error`、`loss`。

定义读出误差后缀和：

\[
\mathcal E_o(t)=\sum_{u=t}^{T-1}E_o(u),\qquad \mathcal E_o(T)=0
\]

设 \(f_i^+(t)\) 为细胞 \(i\) 在 \(t\) 之后的下一次发放时刻；没有则令 \(f_i^+(t)=T\)。本次发放产生的状态只持续到下一次发放之前，因此精确直接读出信用为：

\[
C_i(t)=\sum_{o:(o,i)\in R}v_{oi}\left[\mathcal E_o(t)-\mathcal E_o(f_i^+(t))\right]
\]

\[
\delta_i(t)=(1-q_i(t)^2)\left(\bar h_i(t^+)+C_i(t)\right)
\]

下一次发放及其后的直接读出信用必须在下次发放处结算，不能提前并入本次。未来递归路径贡献由 carry adjoint 承接。反向先清除本次发放细胞的恒等直通，再沿入边散射：

\[
g_{w_{ij}}\mathrel{+}=\delta_i h_j(t^-),\quad g_{b_i}\mathrel{+}=\delta_i,\quad
g_{u_{im,d}}\mathrel{+}=\delta_i x_{t,d}^{(m)},\quad
\bar h_j\mathrel{+}=w_{ij}\delta_i
\]

发放掩码在反向视为常数；有限差分必须远离阈值边界。

读出权重梯度按 fire spans 惰性结算。若发放时刻为 \(f_1<\cdots<f_m\)，补充 \(f_{m+1}=T\)：

\[
g_{v_{oi}}=\sum_{k=1}^{m}h_i(f_k^+)\left[\mathcal E_o(f_k)-\mathcal E_o(f_{k+1})\right]
+h_i(0^-)\left[\mathcal E_o(0)-\mathcal E_o(f_1)\right]
\]

无发放时只剩初始状态乘 \(\mathcal E_o(0)\)。读出偏置梯度为 \(\sum_tE_o(t)\)。该重排与逐事件 \(E_o(t)h_i(t^+)\) 代数等价，不使用无序 atomic。

### 3.6 窗外资格迹与惰性时钟

每条入边资格迹属于目的细胞 \(i\)，共享 `eligibility_last_update`。事件 \(t\) 发放后，时钟变为 \(t+1\)：

\[
e_{ij}\leftarrow(\lambda_i)^{t+1-s_i}e_{ij}+(1-q_i^2)h_j(t^-),\qquad s_i\leftarrow t+1
\]

在任意时钟 \(c\) 物化：

\[
e_{ij}\leftarrow(\lambda_i)^{c-s_i}e_{ij},\qquad s_i\leftarrow c
\]

延迟反馈使用：

\[
L_i(t)=\sum_{o:i\in R_o}v_{oi}e_o(t),\qquad
\Delta w_{ij}^{long}=\eta_{long}L_i(t)e_{ij}(t)
\]

即时预测损失只走窗内精确梯度；延迟反馈只走长资格迹，两条通道不双重计息。窗口边界只清 adjoint，不清 h 或资格迹。

### 3.7 公平裁剪与在线巩固

设实际读出参数数 \(M_R=\sum_o|R_o|>0\)。每组梯度阈值为：

\[
\tau_g=5\sqrt{\frac{m_g}{M_R}},\qquad s_g=\min\!\left(1,\frac{\tau_g}{\|G_g\|_2}\right)
\]

其中 \(m_g\) 是该组实际参数数：输入接触数、\(N\)、边数、\(M_R\) 或输出偏置数。更新使用：

\[
I_p(t+1)=0.999I_p(t)+0.001|g_p(t)|,\qquad
\eta_p=\frac{\eta}{1+\lambda I_p}
\]

普通参数更新为 \(p\leftarrow p-\eta_p g_p\)。仅读出权重使用 L2：

\[
v_{oi}\leftarrow(1-\eta\lambda_d)v_{oi}-\eta_p g_{v_{oi}}
\]

\(\eta=0.003\)，通用默认 \(\lambda_d=0\)，算术探针默认 \(\lambda_d=0.01\)。输入、递归、细胞偏置和输出偏置不做权重衰减。这是无回放的保守可塑性地带，不保证零遗忘。

### 3.8 窗级生长信号

先物化资格迹，再按读出线性聚合窗误差：

\[
C_i^W=\sum_{o:(o,i)\in R}v_{oi}\sum_{t=0}^{T-1}E_o(t)
\]

\[
\Delta_i=|C_i^W-c_i^{old}|,\qquad
s_i\leftarrow0.99s_i+0.01\Delta_i
\]

\[
c_i\leftarrow0.99c_i+0.01C_i^W
\]

\[
m_i\leftarrow0.999m_i+0.001\left(h_i(c)^2+\|e_i(c)\|_2\right)
\]

惊讶是信用创新量，不是信用绝对值；否则学会后信号会长期饱和。三个信号每窗只结算一次，不参与窗内精确梯度。

`surprise_gated_learning` 默认关闭；只有显式开启时才使用以下无阈值信用符号创新门：

\[
a_i=\mathbf 1\!\left[C_i^W\ne0\ \land\ \left(c_i^{old}=0\ \lor\ \operatorname{sgn}(C_i^W)\ne\operatorname{sgn}(c_i^{old})\right)\right].
\]

首窗从零历史建立信用时激活；此后只有当前窗信用与历史 EMA 反号才激活。若 \(\sum_i a_i=0\)，`Life::finish_window` 跳过整窗 BPTT、参数更新、重要度更新和阈值稳态，只继续前向状态、时间、资格迹、能量、生长信号与外部经历游标。激活时仍计算完整窗 BPTT 以保持信用正确，但只更新 \(a_i=1\) 细胞拥有的输入/递归入边、偏置和读出接触；输出偏置只更新被激活细胞连接到的输出。未激活参数不衰减、不更新，未激活细胞不付可塑性能量。

该门是待证伪的学习效率候选，不是能力保证。当前出生图对每个输出连接所有细胞，因此门实际按细胞局部化；若未来改成稀疏读出，没有直接读出接触的隐藏细胞需要改用反向伴随信号定义门，不能长期冻结。

2026-11-27 同口径 smoke（16 细胞、seed 13、1,115,200 事件）中，17,425 窗仅 113 窗激活，累计 230 次细胞更新；候选 valid/test CE 为 7.5467/7.5361，同代码 always-update 对照为 6.4860/6.3110。出生图集合已改为排序后消费 RNG，跨进程同 seed checkpoint 逐位一致；此前基于 HashSet 随机迭代顺序的 smoke 数字全部作废。根因是门过度稀疏，接近停止学习；更具体的结构错误是先对整窗信用求和再比较符号，逐事件正负意外会互相抵消。下一候选必须在事件级定义惊讶，且门计算本身不能变成 O(T*N*O) 而吃掉稀疏收益。事件级输出残差符号门只读探针在 17,653,048 事件、275,828 窗上激活 275,828/275,828 窗、17,445,420 事件（98.8%）；Rademacher 残差证明其条件激活概率至少 1/2，因此该规则普遍 Ω(T)，不能作为稀疏方案。正式下一候选必须使用幅度校准＋MDL 付费。当前聚合候选默认关闭，仅保留显式开关与证据。

设当窗同时满足 \(i\ne0\)、健康、无外部资源压力、\(|c_i|>0.01\)、`age_i>200`、\(E_i>2\) 的细胞集合为 \(A\)，\(M=|A|\)。竞争归一后的分裂概率为：

\[
P_i=\frac{p_{split,i}}{M}\,
\sigma\!\left(\frac{s_i-0.1}{0.1}\right),\qquad i\in A
\]

分母 \(M\) 修正“局部概率被全体重复”的量纲错误，避免正反馈复制；它不设细胞容量上限。细胞仍在同一窗内独立提案，可能有多于一次分裂。

分裂保留母体并生成一个女儿，合称两条谱系。女儿继承 h、程序和节律；细胞偏置 \(b_i\) 与读出接触按 1/2 分配，输出偏置 \(b_o\) 不变，使**分裂瞬时**的 linear 读出之和保持母体函数。递归/输入接触按索引奇偶分配，权重和资格迹随接触移动，总接触数不复制增长；这会有意改变后续动态，不声称长期函数保持。母体和女儿的 `age` 都重置为 0。新增母体↔女儿递归边权重/资格迹/重要度均为 0，避免把母体自边的重要度错映射到新接触。程序基因和 theta 带小变异。

凋亡仅在资源压力且连续 20 窗满足：

\[
|c_i|<0.0005,\quad m_i<0.05,\quad pending_i=0,\quad age_i>200
\]

迟贡献、记忆载体和正 pending 细胞禁止删除。单个细胞数值非法时，只重置该细胞到出生律，整体继续。

### 3.9 能量

每个细胞维护 \(E_i\in[0,10]\) 和 `energy_last_update`。到期事件 \(t\) 先闭式恢复：

\[
E_i\leftarrow E_{max}-(E_{max}-E_i)e^{-r_i^{energy}(t+1-s_i)},\qquad s_i\leftarrow t+1
\]

发放后扣 `fire_cost`；窗末所有细胞先结算到当前时钟，再扣 `plasticity_cost * sum(|delta|)`。闲细胞不在每个事件扫描能量，但窗末仍有全体能量结算，这是当前已知的稠密点。

## 4. 稳态与正式训练路径

细胞阈值使用自身历史发放率：

\[
\theta_i\leftarrow\theta_i+0.001(f_i-r_i^*)
\]

`apply_output_bias_homeostasis` 保留作对照 API，但正式 `Life::finish_window` 不调用它。原因是低方差输出偏置衰减会把预测压回 0.5，直接阻止 unigram 校准。正式路径只使用阈值稳态；若仍出现常量预测，先检查输入覆盖、出生饱和、梯度归约和读出缓存，不新增偏置 clamp。

## 5. 一生上下文与主循环

一生上下文由持久载体组成：

1. 慢载体：权重、图、程序基因、重要度；
2. 快载体：h、相位、pending、资格迹、能量；
3. 事件载体：`total_events`、`last_event_time`、未满窗 tape；
4. 外部载体：单向语料游标由 `total_events` 在重开流时跳过。

`Life::run(events, budget)` 是唯一外部训练入口：

1. 校验时间戳非降、输入/目标模态一致；
2. 映射输入、目标和 mask；
3. 空窗起点执行局部非有限修复；
4. 前向一个事件，累加 loss，追加 sparse record；
5. 未满 64 事件保留到下一次调用；
6. 满窗执行生长信号；显式门控开启时按激活细胞决定是否 BPTT/apply，否则执行全窗精确 BPTT 与一次参数 apply；随后阈值稳态、能量结算、生长/凋亡提案；
7. 清窗口梯度缓冲，保留 h、资格迹、RNG 和生命周期计数。

跨 `run` 分块不得改变窗口边界或参数轨迹。CLI 长跑每 1,048,576 个本次消费事件原子保存一次 checkpoint，调用结束再保存最终状态；周期存档不改变数学轨迹。

## 6. checkpoint schema 4

`src/checkpoint.rs` 使用 28 字节头：`LCELLCKP`、little-endian `u32` schema、`u64` payload 长度、FNV-1a-64 payload 校验。校验和检测损坏，不提供密码学真实性。

payload 依次保存：

- 完整 Config（含 `readout_weight_decay` 与 `surprise_gated_learning`，38 个定宽字段）；
- 细胞状态和程序基因；
- CSR 图、权重、资格迹；
- `readout_bias`、`output_kinds`；
- 梯度、重要度、窗口缓冲；
- 模型时钟；
- Life RNG 状态与缓存正态数；
- 资源压力、窗数、事件数、总 loss、分裂/凋亡/修复计数；
- 未满窗 `StepRecord` 向量与 `window_loss`；
- `last_event_time`；
- 每细胞能量/资格迹惰性时钟；
- `readout_logits` 缓存。

加载时重建 scheduler，校验图维数、缓存维数、有限值、时钟和 pending 窗长度，再原子替换目标文件。schema 3 旧 checkpoint 可读，`surprise_gated_learning` 迁移为 false；其他 schema 不匹配直接拒绝。门控诊断计数只属于当前进程，不影响模型状态，也不写入 checkpoint。

## 7. 多模态事件协议

- `Byte`：8 维 ±1 位，logistic 下一字节预测；
- `Sensor`：8 维归一化数值，linear 下一事件预测；
- `LabeledEvent` 强制输入/目标模态一致；
- 时间戳非降，缺失维度由 mask 处理；
- 新增模态需提供编码、mask 和损失，不新建认知核心。

当前完整训练只使用字节流；传感器是接口与单测覆盖，不是已验收的跨模态学习成果。

## 8. GPU 固定图后端

`src/gpu/mod.rs` 与 `src/gpu/shaders.wgsl` 使用 wgpu 30/Vulkan，正式 batch 恒为 1。并行只发生在同一事件的到期细胞、稀疏接触、输出和源细胞散射组。

精度分层：

- 连续状态、梯度、能量、资格迹：f32；
- ID、边索引、时钟、游标：整数；
- CPU f64 只作正确性基准；
- 禁止把 Vulkan f32 标成 f64。

布局使用 CSR/packed records，不是预先宣称的稠密脑区。每窗 kernels：

1. `forward_due`；
2. `readout_state_eligibility_energy`；
3. `backward_readout`；
4. `backward_delta`；
5. `backward_scatter_readout`；
6. 统计、公平裁剪、重要度和参数 apply 的融合 dispatch。

参数、梯度、重要度、资格迹和 h 常驻显存；训练窗只回读固定统计记录。`audit_snapshot` 是显式测试/维护操作。

GPU 后端当前不支持结构增长；`GpuModel` 的 \(N\)、CSR 和缓冲在创建时固定。CPU↔GPU 对账只覆盖固定图窗口，不能外推为“GPU 已支持终身生长”。

## 9. 数据与评测协议

正式语料只使用显式白名单，禁止网络中文 junk、无许可小说和旧混合流。构建执行 NFKC/空白归一、SHA256 精确去重、char-5 MinHash 近重复簇、簇内同 split、来源/语言/长度分层 90/5/5。test 清单密封，loader 默认拒绝，评估必须显式传 SHA256。

当前构建是 **smoke 子集**，不是完整知识库：`manifest.json` 标记 `full_build_ready=false`、`status=pass_with_warnings`，并明确记录每文件 raw-byte cap。10,332 个保留文档来自 49,793,147 raw bytes；116 个坏行被拒绝；白名单授权有记录，但逐记录许可未独立核验。本轮结果只能外推到该 smoke 子集。

当前数据：

| split | 字节数 |
|---|---:|
| train | 17,718,192 |
| valid | 1,206,185 |
| test | 1,005,242 |

test SHA256：

```text
e102f5c0a3b7e474212a45b2fdb1e51ce7e5606b20d2e6d05b9ff5358187b461
```

同一 train 拟合 unigram/bigram 基线。评估保持参数不变，报告 CE bits/byte、位准确率、参数 digest 和基线。正式能力目标仍预注册为：

- 总 CE 比 bigram 低至少 0.10 bits/byte，且 CI 下界仍低；
- 各主要分层不劣于 bigram +0.05；
- 旧任务回访掉点不超过 5 个百分点；
- 跨模态预测优于独立单模态基线至少 10% MSE；
- 重复 8-gram 不超过 5%，UTF-8 有效率至少 95%；
- CPU↔GPU 参数/状态相对误差不超过 \(10^{-6}\)；
- f64 CPU 存档续跑逐位一致。

这些是验收线，不是当前通过声明。工程阶段已对多个旧 checkpoint 显式打开过 test，因此最终 test 数字只能作为诊断对照，不能再称为“从未查看的最终盲测”；模型修正主要依据 train/valid 曲线。

### 9.1 算术能力探针

算术不是最终语言产品，而是核心学习能力的最小诊断：

\[
a,b\in[0,9],\quad x=(a\ll4)\,|\,b,\quad y=0x40+(a+b)
\]

每个样本只有一个 `LabeledEvent`：8 位 pair 字节输入，8 位 answer 字节目标，全部监督。45 个无序非对角对按 SHA256 排序分 27/9/9，10 个对角对补足后，ordered pair 为 train/valid/test=62/19/19；同一无序对的两个顺序绝不跨 split。

指标包括 answer-byte exact、bit accuracy、masked CE、按 sum 的 macro exact、冷/暖状态和多数类基线。`audit-arithmetic` 另报 cache 重算误差、活跃输入驱动、答案步发放接触、 firing 导数、局部读出敏感度、反事实 logit 差、bias 消融和梯度覆盖。

当前终身细胞线已修复“输入不影响输出”：答案步 Byte 发放接触从 1 增至 9，输入梯度覆盖从 2/37 增至 11/45，反事实 logit 差从 0 增至约 5.69。但 2M 时 train/valid exact 仍低，尚未通过算术能力门；不得把因果链修复冒充学会算术。

## 10. 性能测量

CPU benchmark 通过真实 `Life::run` 路径，不以 `Model::step` 替代。报告 samples/s、updates/s、P50/P95、激活率、边触碰率、逻辑字节和 RSS。GPU benchmark 固定 \(N=1024,T=64,batch=1\)，报告吞吐、P95、VRAM、dispatch 和触碰计数。

接触分配版从 100k 续跑到 1.1M 事件耗时 3.413 秒（约 293k events/s），终点为 142 细胞、424 条递归边、16 个输入接触。1.1M 验证对账：

| 变体 | valid CE | 细胞 | 递归边 | 续跑 1M 耗时 |
|---|---:|---:|---:|---:|
| 完全输入覆盖、无细胞间通路 | 7.1556 | 177 | 177 | 4.927 s |
| 双向接触、复制全部入边 | 7.0059 | 193 | 37,249 | 40.698 s |
| 双向接触、年龄重置、仍复制入边 | 6.9964 | 168 | 28,224 | 33.308 s |
| 双向接触、递归/输入接触分配 | 7.0199 | 142 | 424 | 3.413 s |

以无通路版为基线，最后一行保留约 85% 的验证 CE 改善；相对年龄重置复制版，递归边数约为其 1/67，续跑耗时约为其 1/10。前两种复制路线否决。

最终 CPU 固定图 benchmark（`k=16,T=64`，512 个测量事件）：

| N | events/s | 窗口 P95 | 激活细胞比例 |
|---:|---:|---:|---:|
| 8 | 355,679 | 0.2181 ms | 49.05% |
| 64 | 53,534 | 1.6812 ms | 38.24% |
| 256 | 14,408 | 4.6005 ms | 38.57% |
| 1024 | 3,281 | 20.4854 ms | 35.98% |

最终 GPU 实测（N=1024,T=64,batch=1）：

- 0.296225 MiB/s；
- 303.335 updates/s；
- 19,413 events/s；
- 窗口 P50 3.3077 ms，P95 3.4998 ms；
- 2.043938 MiB VRAM；
- 259 dispatches/window。

旧的 0.25 MiB/s 只作为历史门槛。当前硬目标是 **≥1 MiB/s 且窗口 P95≤1 ms**；按 16 B/event 的逻辑口径，当前约 0.298 MiB/s，仍差约 3.36 倍。该 MiB/s 是名义负载，不是真实语料或 PCIe 流量。CPU 仍近似随 N 线性缩放，因为窗级全体扫描未消除，不能宣称完全稀疏复杂度。

### 10.1 最终实验与能力判定

完整 smoke 训练实际消费 16,553,048 个本次事件，累计 17,653,048 事件、275,828 窗，耗时 833.871 秒；发生 2,547 次分裂、0 凋亡、0 数值修复，终点 2,548 细胞、7,642 条递归边、16 个输入接触。全量终点 valid CE 为 7.2301，诊断 test CE 为 7.1640，均比早期检查点更差，触发过拟合/停止条件。

按 valid 逐段早停，选择 `logs/life-best.lfc`（1,115,000 事件，SHA256 `6266784f851fb3a48c80535c2564f38bd8ac20f360e67e098d5fcdd6ff37410e`）：

| 指标 | 最佳早停模型 | 全量终点模型 |
|---|---:|---:|
| valid CE bits/byte | 6.995367 | 7.230090 |
| 诊断 test CE bits/byte | 6.930033 | 7.164021 |
| 细胞 | 142 | 2,548 |
| 递归边 | 424 | 7,642 |
| 参数 | 2,870 | 50,990 |

同一 valid 上 unigram/bigram 基线为 6.2179/4.1825。最佳模型优于出生基线 7.9974，但仍差于 unigram，更未达到“比 bigram 低 0.10”的预注册线。因此当前结论是：**工程闭环、稀疏生长、续跑和跨实现对账已验证；强学习/生物级学习未验证，不能称为 通用智能。** 最终回归 87/87 通过。

## 11. 文件与函数施工图

```text
lifelong-cell/
  Cargo.toml
  src/
    main.rs          # train/resume/eval/info/bench CLI
    config.rs        # Config、Rng、校验
    event.rs         # Event/LabeledEvent/字节时间线
    model.rs         # Cell/CellProgram/Model、出生图、能量、读出缓存
    graph.rs         # CSR、分裂/凋亡、局部权重复位
    scheduler.rs     # 确定性到期队列
    forward.rs       # 稀疏前向、StepRecord、窗级生长信号
    credit.rs        # 精确 BPTT、资格迹、裁剪、apply
    growth.rs        # 竞争归一分裂、凋亡、局部修复
    checkpoint.rs    # schema 4、schema 3 迁移、原子存读
    stream.rs        # Observation 流和模态解码
    train.rs         # Life::run、跨调用 pending tape
    data.rs          # split、密封 test、流式读取
    eval.rs          # held-out 与 unigram/bigram 基线
    bench.rs         # CPU 真实路径性能计数
    arithmetic.rs    # 算术能力探针、切分、冷/暖评估
    audit.rs         # cache、输入驱动、发放导数、局部敏感度仪表
    gpu/
      mod.rs         # wgpu 固定图窗口
      shaders.wgsl   # 融合 compute kernels
  tests/
    cpu_core.rs
    cpu_hardening.rs
    checkpoint.rs
    cli.rs
    data_loader.rs
    data_stream.rs
    eval.rs
    bench.rs
    gpu_parity.rs
    arithmetic.rs
    audit.rs
```

关键结构：

```rust
struct Cell {
    id: u32, h: f64, b: f64, theta: f64,
    rho: u32, phase: f64, next_due: u64,
    program: CellProgram,
    age: u64, energy: f64,
    energy_last_update: u64, eligibility_last_update: u64,
    surprise_ema: f64, credit_ema: f64, memory: f64,
    pending: f64, health: bool,
    checks: u64, fires: u64, death_streak: u64,
}

struct CellProgram {
    target_rate: f64,
    plasticity_gain: f64,
    split_probability: f64,
    trace_decay: f64,
    threshold_mutation: f64,
    energy_recovery: f64,
    fire_cost: f64,
    plasticity_cost: f64,
    split_cost: f64,
}

struct StepRecord {
    due_ids: Vec<u32>,
    due_z: Vec<f64>,
    fire_ids: Vec<u32>,
    q: Vec<f64>,
    pre_state: SparseState,
    fired_after: Vec<f64>,
    x: Vec<f64>,
    target: Vec<f64>,
    target_mask: Vec<bool>,
    prediction: Vec<f64>,
    readout_error: Vec<f64>,
    loss: f64,
}
```

`SparseGraph` 的索引类型为 `usize/u32/f64` 的 CSR 数组：`in_start/in_src/in_weight/in_eligibility`、`out_start/out_dst/out_edge`、`input_start/input_dim_index/input_weight`、`readout_start/readout_cell/readout_weight`、`readout_by_cell_start/readout_by_cell_out/readout_by_cell_contact`。

## 12. 测试矩阵

| 测试 | 当前实现/期望 |
|---|---|
| 线性/logistic 有限差分 | 五组参数相对误差 <1e-5，远离阈值边界 |
| 独立稠密 BPTT 归约 | 最大绝对误差 <1e-12 |
| 稀疏掩码/自边 | 与独立参考一致 |
| 状态持续 | 闲细胞 h 逐位不变 |
| 公平裁剪 | 同 RMS 组裁剪后每参数 RMS 相等 |
| 窗缓冲清零 | 连续两窗与新窗口参数差为 0 |
| `run` 分块不变 | 200 事件一次跑 vs 37/64/99 分块，参数/h/RNG/计数逐位一致 |
| 字节时间线 | `[a,b,c,d]` 只预测 `(a,b),(b,c),(c,d)` |
| 出生输入覆盖 | 1/3/8 细胞出生均覆盖全部输入维；细胞0覆盖全部输入维 |
| 输入锚 | rho1/phase0/零火耗、每事件发放、禁止分裂/凋亡、修复后通路非零 |
| readout-only L2 | 只衰减读出权重，CPU/GPU apply 对账 <1e-6 |
| 因果仪表 | cache重算、输入驱动、发放导数、局部敏感度、反事实logit与梯度覆盖 |
| 算术探针 | 62/19/19无泄漏切分、一事件监督、冷/暖评估、确定性resume |
| 竞争归一生长 | 64 细胞、128 窗、p=0.02 时不出现指数复制 |
| 一母分裂 | 分裂瞬时 linear 读出和误差 <1e-12；递归/输入接触分配不复制 |
| 零权细胞间接触 | 母体↔女儿双向边存在，weight/eligibility/importance 均为 0 |
| 凋亡保护 | 正 pending/记忆载体不得删除 |
| 局部故障 | NaN 只重置相关细胞，全局时钟继续 |
| checkpoint | 1000 event 后存读，下一 100 event 逐位一致 |
| CPU↔GPU | 固定图参数/状态/梯度/资格迹相对误差 <1e-6 |
| 无学习对照 | lr=0 时参数 digest 不变 |
| 惊讶门语义 | 零历史或信用反号激活，同号/零信用不激活 |
| 门控局部冻结 | 未激活细胞参数与重要度、未激活输出偏置逐位不变 |
| 预期窗跳过 | 重复预期窗的参数、重要度与阈值逐位不变 |
| 门控默认关闭 | 正式路径保持 always-update，候选只由显式开关启用 |
| 跨进程确定性 | 同 seed 两次独立 CLI 训练 checkpoint 逐位一致 |
| schema 3 迁移 | 旧 checkpoint 读取后门控关闭，参数与事件数不变 |
| 数据密封 | test SHA 不进入 train 清单，缺 SHA 拒绝评估 |
| 对照偏置稳态 API | 仅验证函数本身，正式训练不调用 |

### 12.1 复现命令

在 `lifelong-cell/` 目录执行：

```bash
cargo test --release
cargo test --release --features gpu --test gpu_parity -- --nocapture
cargo run --release --quiet -- bench --cells 1024 --samples 512 --mode benchmark
cargo run --release --quiet -- train --events 100000 --state logs/life.lfc
cargo run --release --quiet -- info --state logs/life.lfc
cargo run --release --quiet -- eval --state logs/life.lfc --split valid
cargo run --release --quiet -- eval --state logs/life.lfc --split test --test-sha256 e102f5c0a3b7e474212a45b2fdb1e51ce7e5606b20d2e6d05b9ff5358187b461
cargo run --release --quiet -- train-arithmetic --events 500000 --state logs/arithmetic.lfc
cargo run --release --quiet -- eval-arithmetic --state logs/arithmetic.lfc valid
cargo run --release --quiet -- audit-arithmetic --state logs/arithmetic.lfc
cargo run --release --quiet -- demo-arithmetic --state logs/arithmetic.lfc --a 2 --b 3
```

`train --events` 是本次调用预算，不是总事件目标；`--resume` 会按 checkpoint 的 `total_events` 跳过已消费语料。完整 smoke 子集可继续：

```bash
cargo run --release --quiet -- train --resume --events 20000000 --state logs/life.lfc
```

语料耗尽时实际消费数会小于请求预算，JSON 中的 `events` 与 `total_events` 分别报告本次和累计。

## 13. 停止条件

1. 数学归约或 CPU↔GPU 对账失败：停止训练，先修实现。
2. 16 MiB 内 held-out 无改善且低于不学习对照：停止，重查数据、接触和信用。
3. 任一列范数 >1000 或 loss 非有限：停训并保留现场。
4. 旧任务掉点 >5 个百分点且无法定位：停止扩张数据。
5. 两轮性能优化后固定图 benchmark 仍 <0.5 MiB/s，或架构样机仍未达 ≥1 MiB/s/P95≤1 ms：报性能阻塞，不缩 N/k/T 冒充解决。
6. 语料许可/来源不明：排除该文档。
7. 细胞数增长但 held-out 不改善：停止把结构增长当能力，先查分裂是否只复制连接。

## 14. 尚未解决的研究问题

1. 分裂只保证瞬时 linear 读出之和；递归/输入接触分配会改变后续动态，长期函数保持不作声明。
2. 无回放长期保持旧知识尚未验收。
3. 超过信用窗的精确信用需要前向灵敏度，内存随参数量增长；窗外资格迹仍是近似。
4. CPU 窗级生长/能量/读出 span 结算的全体扫描尚未消除。
5. GPU 固定图吞吐已过第一阶段，但 P95 与终身生长集成未完成。
6. 自由生成的曝光偏差、跨模态迁移和生物级学习效率均未证实。
