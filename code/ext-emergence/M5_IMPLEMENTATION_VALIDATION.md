# M5 Universal Composition 机制层验收记录

日期：2026-11-01  
分支：`m5-universal-composition`  
理论冻结点：`m5-theory-frozen`  

## 结论

**M5 底层统一组合物理的机制门禁通过。**

这里的“通过”只表示：此前由引擎写死的“单粒子 = 生命、单粒子自动分裂、群体只能做观察统计”三类主要结构天花板，已经被一组更低层、可组合、局部且守恒的物理原语替代，并且这些原语同时存在于同一个 M5 step 中。

它**不表示**已经观察到合作、对抗、捕食、共生、寄生、分工、群体繁殖、学习、连续思维或智能。这些只能由后续预注册长程实验和因果分析证明。

## M5 一次性开放的物理空间

M5 正式引擎同时具备：

1. 整数构造物质量子与显式自由能；
2. 局部碰撞、排斥、压缩与机械损伤；
3. 可局部形成、释放、拉断的动态 bond；
4. bond 上的通用信号耦合与有损能量流；
5. 局部构造替代旧 `theta -> divide`；
6. `NASCENT` 未完成构造态与有限带宽信息复制；
7. 多模板遗传复制；
8. 点变、插入、删除、连续片段重复；
9. 可增长 reaction-v2 genome；
10. 随 genome 增长的内部持续状态；
11. 外部持久局部 substrate；
12. 通用局部化学场；
13. 工程容量截断计数器，正式实验命中即视为容量审查风险。

M5 动力学中不存在 `organism/species/group/predator/cooperator/fitness/neuron` 等高层对象，也不存在旧 Stage1 `theta/w/u/sigma` 遗传特权轴。

## 关键机制验证

`tests/gpu/test_m5_core.py` 验证：

- reaction-v2 64-bit 逻辑指令完整编码/解码；
- 整数物质经过死亡仍精确守恒；
- 构造开始先占物质、不是瞬时出生；
- genome 按有限带宽逐条复制；
- 部分复制只对实际复制指令收费，不重复工作；
- bond 能量传输只产生声明的损耗；
- 内部持续状态遵守 read-old / write-next；
- builder 死亡会使未完成构造失败并返还物质；
- bonded 多模板确实可混合遗传来源；
- same-seed 全持久状态逐位确定。

结果：**10/10 passed**。

## 组合性与局部性

`tests/gpu/test_m5_composition.py` 通过真实 bond / construction 物理验证：

- 链结构可达；
- 环结构可达；
- 分叉结构可达；
- bond 超过物理断裂距离会真实断开；
- bond 信号只影响局部连接邻居，非邻居无捷径；
- M5 执行 AST 中没有旧 `divide_serial/theta/group/species` 动力学入口；
- 同一个结构可以在不同局部物质位置连续构造多个新单元；
- 新构造单元可以随后通过同一 bond 物理形成不依赖 builder 的独立连通分量。

这些测试只证明低层物理表达能力，不把链/环/分叉定义成适应度目标。

## 开放遗传变异

`tests/gpu/test_m5_mutation.py` 走真实 `NASCENT -> finite-bandwidth copy -> ACTIVE` 路径验证：

- 点变概率 1 时，每个复制 reaction 精确翻转一个 64-bit 位；
- 插入真实增加 genome 长度；
- 删除真实减少 genome 长度；
- 连续片段重复真实增加 genome 长度；
- 零变异时同一路径逐字精确复制；
- 工程 genome cap 未被这些验收触发。

## M5 checkpoint

新增 `alife/gpu/m5_checkpoint.py`，与旧 M1–M4 checkpoint 明确分离。

持久化内容包括：

- ACTIVE / NASCENT phase；
- 位置、速度、能量、PID、年龄；
- genome 长度和完整 reaction-v2 字；
- 内部持续状态；
- 上一步 surface signal 与 bond net flow；
- builder / build_start / copy_progress / copy_target / 结构复制误差状态；
- 资源、damage、双缓冲化学场、自由物质、persistent substrate；
- 完整 bond 图；
- PID counter 与 unit/genome/bond capacity counters；
- 当前 chemical ping-pong side。

空间索引、bond 邻接和 free list 属于派生状态，恢复后确定性重建。

验收包括：

- checkpoint 边界同时存在 bond + NASCENT + 非零上一轮信号/能量流；
- 恢复继续运行与不中断运行的持久状态 SHA256 digest 完全一致；
- chemical ping-pong 和三个容量计数器精确保留；
- state 文件损坏会被 SHA256 拒绝；
- M5 loader 明确拒绝旧 M4 checkpoint 元数据，不偷偷解释成 M5 世界。

## 独立能量 / 物质审计

`alife/gpu/m5_energy_audit.py` 不修改生产动力学，只提供 CPU float64 / integer 独立账本函数。

`tests/gpu/test_m5_energy_audit.py` 将新增能量路径隔离后运行真实完整 M5 step，独立验证：

1. resource regen 外部自由能注入；
2. resource -> unit uptake 只是内部转移，不凭空生能量；
3. maintenance / reaction execution / movement / state write / substrate write / chemical emit / damage 的主动耗散；
4. bond 创建成本、维护成本与 flux loss；
5. construction seed energy 只是 builder -> NASCENT 转移，只有 start cost 是耗散；
6. copy cost 精确随实际复制指令数增长；
7. builder death 导致 NASCENT abort 时，物质返回但未完成结构中的能量耗散。

结果：**7/7 passed**。

物质账本使用整数：

```text
free_matter + ACTIVE unit 数 + NASCENT unit 数
```

在机制验收路径中保持精确守恒。

## 中文观察器

M5 复用现有单窗口观察器，但观察层不回写引擎。

M5 专用快照新增：

- ACTIVE / NASCENT；
- 动态 bond、强度、平衡长度、上一轮能量流；
- 观察者计算的连通分量 ID 与大小；
- builder PID、复制进度/目标长度；
- reaction-v2 64-bit 原始码与中文解释；
- 内部持续状态；
- 自由构造物质图层；
- resource / damage / persistent substrate；
- unit/genome/bond capacity counters。

连通分量只由观察器 union-find 计算，component id 取该分量最小 PID，**绝不写回 M5Engine**。

快照写出前后持久状态 digest 完全相同，证明观察器是只读旁路。

## 测试结果

冻结前实际结果：

- M5 全专项：**35/35 passed，47.38 s**；
- 完整 GPU 历史套件：**93/93 passed，188.06 s**；
- CPU 旧套件（排除 GPU）：**25/25 passed，16.11 s**；
- VS Code/MoonCode diagnostics：M5 preview 与 live viewer **0 error / 0 warning**；
- `git diff --check`：通过。

## 当前科学边界

现在可以说：

> 世界已经不再把“单个粒子”写死为唯一复制主体。局部物质单元可以通过同一套开放遗传程序形成/断开连接、传递能量和信号、构造新单元、有限带宽复制并混合模板，因此合作、冲突、寄生、共生、捕食、分工、多体复制和分布式计算在物理上都有统一表达空间。

现在仍然不能说：

- 已经出现上述任一种高层行为；
- 已经出现稳定多细胞个体；
- 已经出现学习或智能；
- 当前默认成本参数就是“正确生态尺度”。

下一科学阶段不是继续新增“合作/攻击/分工”等功能，而是**冻结一套同时覆盖 P1–P7 的物理尺度预注册协议**，只按存活性、数值稳定性和工程容量不截断来筛选可运行尺度；禁止按“哪组看起来更聪明”挑参数。随后才进入真正的长期自由进化。
