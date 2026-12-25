# M3C 开放遗传物理尺度预注册协议

日期：2026-10-31  
状态：**先冻结协议，再运行结果**。  
前置：`m3b-genome-program`。

## 1. 为什么不选一个“正确”的能耗数字

数字世界里不存在可从自然常数推导出的“复制 32 bit 必须消耗多少现有能量单位”。如果直接写一个数，就是人为猜测。

因此 M3C **不寻找单一最佳参数**，而是冻结一个小型、无结果导向的参数世界族：

```text
3 个信息成本尺度 × 3 个突变尺度 = 9 个 regime
```

以后长期开放进化保留所有通过基本生存/数值验收的 regime；失败的 regime 也保留为结果，不事后调参救活。

## 2. 信息成本尺度

只用已经存在的两个物理成本作为无量纲参照：

- `division_cost`：一次分裂的已有固定成本；
- `maintenance`：一个时间步的已有维持成本。

初始开放 genome 长度固定为 `L0 = 8 words`。

定义 cost fraction `c`：

```text
genome_copy_cost_per_word = division_cost * c / L0
genome_exec_cost_per_word = maintenance   * c / L0
```

所以初始 8-word genome：

```text
一次复制额外支付 c × division_cost
每一步执行额外支付 c × maintenance
```

三个尺度预注册为：

```text
C1 low     c = 0.01   （初始 genome 成本 = 对应原成本的 1%）
C2 medium  c = 0.05   （5%）
C3 high    c = 0.20   （20%）
```

这不是声称 1/5/20% 是自然真值；它们是跨一个数量级以上的敏感性世界族。**不从三者里挑“最好”的一个。**

随着 genome 变长，成本线性增加，因此复杂遗传信息必须用生态收益支付自身复制与执行成本。

## 3. 突变尺度

已有 Stage 1 的离散 marker mutation probability：

```text
mu0 = marker_mut_prob = 0.01 / birth
```

M3C 只用它做数量级参照，不新增“智能突变奖励”。

给定 multiplier `m`：

```text
point_rate     = 2.000 * mu0 * m
insert_rate    = 0.500 * mu0 * m
delete_rate    = 0.500 * mu0 * m
duplicate_rate = 0.125 * mu0 * m
```

三个尺度：

```text
M1 slow    m = 0.5
M2 medium  m = 1.0
M3 fast    m = 2.0
```

对应：

| regime | point | insert | delete | duplicate |
|---|---:|---:|---:|---:|
| slow | 0.010 | 0.0025 | 0.0025 | 0.000625 |
| medium | 0.020 | 0.0050 | 0.0050 | 0.001250 |
| fast | 0.040 | 0.0100 | 0.0100 | 0.002500 |

结构变异远低于“每次复制都重写 genome”；绝大多数出生仍保持结构连续性。duplicate 比 insert/delete 更低，因为一次 duplicate 可以增加多个 word。

## 4. 固定规则

所有 9 个 regime：

```text
open_genome_enabled = True
genome_program_enabled = True
genome_init_words = 8
genome_max_words = 64
初始 genome words 全 0（无程序行为）
```

其余生态物理使用冻结 Stage 1 选中的配置，不为了 M3 调资源、损伤、移动、死亡、分裂阈值。

## 5. 两阶段运行，规则预先固定

### Phase A：screen

目的：检查世界是否数值可运行、是否立即灭绝、结构突变是否真的能进入遗传池。

```text
seed = 0
steps = 2000
9 regimes 全跑
```

### Phase B：validation

Phase A 后**不改参数定义**。所有通过 basic viability 的 regime 都跑：

```text
seeds = 1, 2, 3
steps = 8000
```

不因为 seed0 某个 regime “表现最好”而只保留它。

## 6. Phase A basic viability 判据

每个 regime 单独判：

1. `min_pop > 0`：没有灭绝；
2. `final_pop >= 0.15 * n_init`：沿用 Stage 1 的最低存活尺度；
3. 所有粒子状态有限、能量非负；
4. 所有 `genome_len ∈ [0, genome_max_words]`；
5. 没有 checkpoint / deterministic contract 失败。

这些判据只决定该 regime 是否值得进入 8000-step validation，不定义“智能好不好”。

## 7. 开放性观察指标（不是适应度）

每 100 步只读采样：

- population；
- divisions；
- genome length min / median / mean / p90 / max；
- fraction at `genome_max_words`；
- unique genome sequence count；
- active individuals containing at least one actionable word 的比例；
- observed min/max genome length；
- nonzero word fraction。

“actionable word”只表示：当前编码的 destination 是 move/uptake/emit 通道且 gain 非零。它**不等于有益，也不等于智能**。

## 8. M3C / M3 总验收

M3C 成功不是“某个参数长得最聪明”。要求：

1. 9-regime screen 完整保存，不挑结果；
2. 至少一个非零成本 regime basic viable；
3. 至少一个 viable regime 实际观察到 `genome_len < 8` 和 `genome_len > 8`，证明结构空间双向可达；
4. 至少一个 viable regime 观察到 actionable word 进入存活种群，证明随机遗传变化能进入真实行为通道；
5. genome 不出现数值越界或负能量作弊；
6. 进入 Phase B 的所有 regime 按原参数跑 seeds 1/2/3 × 8000，不修改参数救结果；
7. M3A/M3B/M2/Stage1 回归继续全绿。

满足后，M3 正式结束。

M3 的结论只能是：

> 世界不再把遗传复杂度固定为 5 个旋钮；可变长遗传描述能够变异、组合并控制最低层局部行为，同时复杂信息需要支付复制和执行成本。

仍然**不能**声称出现学习、记忆、神经或智能。

## 9. M4 的门槛

M3 结束后才开始 M4。M4 要解除第二个关键天花板：

```text
跨时间内部状态数量/结构可以被 genome 使用并增长
+
生命可以写入持久外部 substrate
```

M4 不会预定义“memory cell”或“neuron”；只允许状态在物理上持续，并允许开放 genome 读写它。
