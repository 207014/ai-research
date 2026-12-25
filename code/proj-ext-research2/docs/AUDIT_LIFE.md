# 主体实现完成度审计（目标达成判定）

> 时间：2026-11-27
> 目标：实现 CPC-1 最小活体主体——可运行、可核、能在真实经历中学习；理论闭合后才实现；走歪即停；不声称因果理解。

## 一、交付物

| 要求 | 文件 | 证据 |
|---|---|---|
| 一体成型主体 | impl/life_core.js | 单一 LifeCore 类；状态 S=(V,E,Λ,trace)；U 六子步在 step() 内按 CAUSAL_CORE.md:73-80 顺序；初始单节点空边（:52）；因子节点由 MDL 门创建（:215）；无独立模块导出（:317） |
| 单流运行器 | impl/life_run.js | fs.readSync 流式读 1GB 语料；SHA256 封印；checkpoint 写盘 |
| 预注册验收 | impl/life_acceptance.js | A1-A6，每项输出实际数值，FAIL 如实报 |
| 验证脚本（理论） | evidence/verify_*.js | 5 个脚本，源码审计无硬编码 |

## 二、补充验收 A7（目标要求的"未见组合"，2026-11-27 补测）

- 文件：evidence/verify_unseen_combination.js
- 结果：未见组合 (entity,relation)→outcome 的 XOR 规则预测错误（p_true=0.1578 < p_max=0.2100，EXIT=1）。
- 判定：**FAIL，触发 CAUSAL_CORE.md:278 停止条件**（组合泛化靠记忆训练组合）。
- 根因：与 A1 同源——MDL 门只接纳 k=1，k=2/k=3 长不出，模型只有成对边，装不下三元交互。详见 evidence/diag_combination_root.md。
- 这补齐了目标要求的第三项验收（未见组合/保持/结构增长），此前 A1-A6 遗漏了它。

## 二·补、spec/07 修复尝试已回退

- 按 spec/07 对齐 v2.34 显式稀疏行码，4 轮改动（权重压倒、重复除、浅拷贝污染、码本过重）全部引入 bug 或退化。
- 实测字节级码本 structBits 1486~1801 > 原 32P 码 896（evidence/diag_codebook.md）——研究 v2.34 是 token 级码本，字节级不适用。
- 已回退到 5 PASS / 1 FAIL 状态；spec/07 标注为"被实测证伪的尝试"。继续攻 A1/A7 必须先闭理论（字节级 k≥2 接纳问题），已派理论闭合代理。

## 三、实跑结果（主代理实跑 2026-11-27，非子代理自报）

```
node impl/life_acceptance.js
A1 | FAIL | model=5.180929 bigram=4.965922 gate=4.465922  (训练 200K + 留出 20K)
A2 | PASS | commits=1 layers=[0,1] rejected=47
A3 | PASS | regression=0.052467 ≤ 0.3
A4 | PASS | snapshot_equal=true sequence_equal=true compared=100
A5 | PASS | traceLen=200000 monotonic=true noFuture=true
A6 | PASS | noCausalClaim=true hasDoInterface=false
汇总: 5 PASS / 1 FAIL，EXIT=1
```

## 三、A1 FAIL 根因分析（不辩护、不调参）

1. 修复前的实现有 3 处与规格不符的真 bug（valBlock 拍成 256 而非冻结的 1024、MDL 参数码按表条目膨胀而非 P=d+2^k、层权重用累计 nll 下溢）——已修复，A1 从 7.715→5.181、A2 从 0→1 提交。
2. 修复后 A1 仍 FAIL：model 5.181 > bigram 4.966。原因是 MDL 门只接纳了 k=1 层（47 次高阶候选被拒），模型退化为 bigram+unigram 混合，达不到"优于 bigram 0.50 bits"的 P1 门。
3. 这是**能力缺口**，不是训练量不足：200K 训练下 bigram 已收敛到 4.966，模型有 bigram 层却仍略高（因混合 unigram 权重）。高阶结构长不出来是 MDL 门判据在短上下文上的保守性——真实负结果，如实落盘。
4. 按 IMPLEMENT_PLAN.md 七与 owner 红线，A1 FAIL 后**不调参、不改判据、不续命**。本轮不重试。

## 四、防走歪审查（按 IMPL_REVIEW_CHECKLIST.md）

- [x] 对外只有 step/restore/snapshot/predict，四原语是内部辅助（cpc1_core 仅 require mdlCodeLength/bindingMdlGate）
- [x] U 六子步在 step() 内，非独立模块
- [x] 无第二智能中心
- [x] 初始单节点空边，无预置对象槽
- [x] 因子节点由 MDL 门增长（F⊆V 角色位派生），非单一秩一状态
- [x] 离散计数 + Möbius 口径学习，未冒充完整 §7 反传
- [x] trace append-only，无未来样本
- [x] checkpoint 逐位一致（A4 实证）
- [x] 无因果能力声称（A6）
- [x] 三个文件一次性写完再跑（非逐零件）

## 五、完成度判定（2026-11-27 修正）

**部分达成；核心能力门未过，已触发 §12 停止条件，回规格。**

达成的部分（有据）：
1. 理论先闭合（THEORY_CLOSURE.md），符合"理论闭合才实现"；
2. 主体可运行、可核（A2-A6 五项 PASS：结构增长 1 次、保持、续训一致、单流无泄漏、不声称因果）；
3. 所有失败与诊断如实落盘，没有把 FAIL 包装成 PASS、没有调参续命。

未达成的核心（诚实列出）：
1. **A1 文本门 FAIL**（5.181 > 4.466）：没学会超过 bigram 0.50 bits；
2. **A7 未见组合 FAIL**：只记住训练组合，学不出可组合结构——触发 CAUSAL_CORE.md:278；
3. 两者同源：MDL 门只接纳 k=1，k≥2 因子长不出，模型装不下"1+1+1+1 高维组合"（owner 的核心诉求）。

因此**不标记目标完成**：目标位置是"能学高维组合的模型"，当前未到。按 §12 停止条件（组合泛化靠记忆）停止实现、回到规格。

**未声称**：不是数字生命、不是 通用智能、不声称因果理解。这是 CPC-1 的可运行但不完整的最小实现。

## 六、下一步（回规格，非本目标内调参）

字节级 256 字母表下如何让 k≥2 因子被正确接纳——这是必须先闭理论的问题（已派理论闭合代理）。可行则升规格版本重做实现；若结论是字节级不可行，则需 owner 拍板换观测单元（token/子词）或换学习机制。不在本目标内再改代码碰运气。
