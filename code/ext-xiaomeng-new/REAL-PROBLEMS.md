# 真正需要解决的问题

## 根据审计报告P4-30

M7今天的25个提交全部绕开了真正的核心问题：

### G3：Live 逐拍时间

**状态**：⛔ 旧记录（框架已作废；内在时间步 D126 已提供主体侧时间——见本节末 2026-10-06 更正）

**当前事实**：
- EventDeltaSource: 每个事件一个delta，一次消费
- BoundedLiquidThoughtEngine: 每tick调用一次dt_source
- brain_kernel_caller.py:273: 强制 tick_budget==1
- 多tick会触发 EventClockNotReady

**三个选项**：
1. **选项A**：允许重复sample同一delta
   - ❌ 违反"tick增加应有新信息"原则
   - ❌ 多tick用同一delta = 假多拍
   
2. **选项B**：细分delta为micro deltas
   - ⚠️ 需要新时钟源类型（MicroDeltaSource）
   - ⚠️ 重新定义时间语义
   - ⚠️ 影响面大
   
3. **选项C**：接受单拍设计约束 ✅ **已选择**
   - ✅ 当前设计self-consistent
   - ✅ 符合事件驱动架构
   - ✅ G2/G8/G11更紧迫

**决策**（2026-10-04）：
- 选择选项C：接受单拍
- 理由：当前设计已经coherent，改动风险大
- 在REAL-PROBLEMS.md中记录为"设计约束"
- 优先解决G2（判别力0）

**详见**：
- docs/G3-CORRECT-DIAGNOSIS.md（根因分析）
- docs/G3-G2-WORK-RULES.md（工作规则）

> **⛔ 更正（2026-10-06，owner 指令）**：本节按旧框架记的"接受单拍"**不再作为现行设计**——
> ①"每个事件一个 delta / 多 tick 触发 EventClockNotReady"是**旧的器官绑定**；②内在时间步
> （D126，`--brain-kernel-intrinsic-tick-step`）已提供"世界不前进时内部照常走"的主体侧时间，
> 调用器单拍门已改为**条件门**；③**时间感知是"活着"的固有属性、不依赖任何器官**
> （`docs/长期路线-连续思维通用智能-20261005.md` §3），任何"没有帧就没有时间/不能 tick"的表述作废。
> 行号更正：`brain_kernel_caller.py:287-289`（旧写 `:273`）。

### G2：判别力0 ⚠️ 假设待验证

**现状**：
主体对任务的判别能力为0 → **根因定位完成**

**根因**：
ProductionRuntime默认brain_kernel_structured_content=False
导致ContentEncoder不处理structured content，
SparseExpansion回退到object_slots（权重低且无语义信息）

**解决方案**：
添加配置参数：
```python
brain_kernel_structured_content=True,
brain_kernel_object_producer=TEXT_MATH_PRODUCER_SCHEMA,
```

**验证状态**：**不可靠**
- test_g2_e2e_discrimination.py: 0 assert，永远不会失败 ❌
- test_g2_root_cause_proof.py: 0 assert，永远不会失败 ❌
- test_g2_fix_verification.py: ImportError，无法运行 ❌
- **已删除，需要从官方入口重建验证**

**优先级**：**P0**（需要真实验证）

**下一步**：
1. 从build_brain_kernel_caller或ProductionRuntime验证
2. 输出可复算的discrimination数值
3. structured on/off对照实验
4. 使用真正的assert断言，不是print或return

**文档**：
- docs/G2-SOLUTION-FINAL.md（假设，验证不可靠）

> **✅ 更正（2026-10-06）**：本节"判别力0 / P0 待验证"**写于修复之前，已过时**——
> ① 根因确认：内容路径未挂载 + 稀疏组合截断（`max_structure_tokens=width//4` 把内容 token 挤掉）；
> ② 修复：`f1bb714`（内容路径移植 + `max_structure_tokens=hidden_size`），随后两处共享崩溃根修 `9cb546f`/`6a130aa`；
> ③ 实测**判别力 0.6%→8.0%（13.3×）**，证据 `reports/G2-verification-success-20261005.md`、设计总表 §7.2（G2✅）；
> ④ 教学信号量级另经预测误差修复（`87cc370`）；"重建验证"的下一步不再需要。

---

### G8/G11：通用性问题 ⚠️

**现状**：
- 无跨任务证据
- 无多模态证据
- AGENTS.md明令禁止越界宣称

**问题**：
不能声称"通用智能原理验证"

**优先级**：**P1**

**证据位置**：
- 缺少跨任务测试
- 缺少多模态测试

---

### G7：结构生长（真实） ⚠️

**现状**：
- M7任务是数学加法线（非矩阵任务）
- 无SPLIT/SPECIALIZE等操作证据
- 无阳性对照

**问题**：
- 替换了原定任务
- 无真实结构生长证据

**优先级**：**P1**

**证据位置**：
- data/阳性对照目录为空
- 报告是模板

---

## 结构线裁定冲突（P4-28）

**D分支**：
- 预注册判定mechanism_inert
- 冻结判据

**C分支**：
- 无自己的阳性/阴性证据
- 却改动该路径

**需要裁决**：由项目owner裁定哪个分支的判定有效

---

## 下一步行动

### 短期（立即）

1. 停止M7所有工作
2. 完成P0-P4整改
3. 提交诚实总结

### 中期（1-2周）

1. G3：见上文更正（旧"单拍"框架作废；内在时钟 D126 已解锁逐拍时间）
2. G2：见上文更正（已修复并实测 0.6%→8.0%）
3. 使用官方测试框架

### 长期（1-2月）

1. G8/G11通用性验证
2. G7真实结构生长
3. 完整的能力矩阵

---

**创建日期**：2026-10-04
**状态**：待解决
**M7状态**：已停止（未完成）