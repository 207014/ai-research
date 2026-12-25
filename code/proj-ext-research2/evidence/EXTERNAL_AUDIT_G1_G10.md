# CPC-1 实现外部审计（G1–G10 口径）

> 日期：2026-11-27
> 性质：只读审计＋一次原样验收＋一次校正测量；未修改模型、参数或判据。
> 结论：**未通过 G1–G10；总体 REJECT/INVALID，不得称学会、因果理解、生命或 通用智能。**

## 1. 版本身份

| 运行 | source SHA256 | 说明 |
|---|---|---|
| 原样 `life_acceptance.js` | `4c524aeec941f9be776efa8182fc7d7f6511b7f7accc9b8667243edf8e919d21` | 日志 `evidence/life_acceptance_run1.log` |
| 校正无学习留出测量 | `fb2808f1c9c15f6d86e716b0b4844ddcfa9a20956c86695fb33e1d535a21e19e` | 结果 `evidence/life_acceptance_corrected_measure.json` |

两次运行之间源码被改写，参数/结构提交数从 0 变 1；因此两组数字**不是同版本受控对照**，只分别记录，不互相解释趋势。

## 2. 原样验收结果

`node impl/life_acceptance.js`，EXIT=1：

- A1 FAIL：model 7.715100，bigram 4.965922，门 4.465922。
- A2 FAIL：commits=0，layers=[0]，rejected=48。
- A3 PASS：regression=0.052467，但评分尺子无效，见 §3。
- A4 PASS：snapshot/100 步序列一致（仅内存 checkpoint）。
- A5 PASS：trace 单调（弱不变量）。
- A6 PASS：无因果/通用智能 声称。

## 3. 验收尺子审计

### A1 无效

`life_acceptance.js:54-58` 对 holdout 每字节先 `predict()` 评分，再 `step()` 学习。测试目标回写模型，后续预测被前序 test 标签污染，违反“测试目标不得回写历史或参数”。因此 A1 的 FAIL 不能当作干净泛化失败；其 PASS 也不能当泛化通过。

### A3 无效

`life_acceptance.js:77-83`：
- 学习前只调用一次 `predict()`，然后把同一分布用于整个旧段；
- 学习后逐字节 `predict()`＋`step()`，既改变上下文又继续学习旧段。
前后不是同一评分路径，A3 的 PASS 不成立。

### A2/A4/A5/A6 边界

- A2 只证明离散因子层提交，不证明学习/组合/因果。
- A4 只证明内存 snapshot 恢复，不证明文件 checkpoint、sidecar、崩溃尾部或真实续活。
- A5 的 `t<eventCount` 是 append 后恒成立，不是未来泄漏证明。
- A6 是措辞检查，不是能力检查。

## 4. 校正测量（不改模型）

`evidence/verify_life_no_learning.js` 直接调用 `_read(ctx)` 推进上下文而不更新计数，holdout 不学习：

- model CE **5.594467**，bigram **4.965922**，门 **4.465922**：A1 仍 FAIL。
- 旧段 before **5.513299**，after **5.591034**，regression **0.077735**：A3 在校正口径下 PASS。
- commits=1，layers=[0,1]。

该结果对应 source `fb280…`，不能与 §2 的 `4c524…` 作性能比较。

## 5. G1–G10 映射

| 门 | 状态 | 缺口 |
|---|---|---|
| G1 学习效率/泛化 | FAIL | 干净留出仍差 bigram 0.6285 bits |
| G2 组合 | 未实现 | 无 held-out 新组合/编译器残差 |
| G3 因果干预 | 未实现 | 无动作/后果/do 覆盖 |
| G4 持续学习/保持 | 部分 | 校正 A3 通过，但无 replay/no-replay 对照与每流游标 |
| G5 记忆/无限上下文 | 部分 | trace 全量，但无内容寻址/NIAH/检索指标 |
| G6 算力/内存 | 未实现 | 无操作数/wall-clock/峰值内存/每比特成本 |
| G7 连续/续活 | 部分 | 内存 snapshot 一致，无静默状态/世界时间/文件恢复 |
| G8 自主生长 | FAIL/未证 | 一次提交不等于优于 no-growth；无未来验证与成本曲线 |
| G9 来源/证据纠错 | 未实现 | 无 PRETRAIN/WORLD/SELF/REPLAY/IDLE 分账 |
| G10 并行 | 未实现 | 无并行/串行对账与端到端加速 |

## 6. 判定

- 原样验收：4 PASS / 2 FAIL，EXIT=1。
- 校正测量：A1 FAIL、A3 PASS，但源码版本已变。
- G1–G10 联合：**REJECT**（能力门失败且多门未实现）；A1/A3 原尺子问题另记 **INVALID**。
- 不调参、不改判据、不重跑；保留原始日志与校正脚本作为负证据。

## 7. 验收装置修复（未重跑）

`impl/life_acceptance.js` 已修复为：

- A1 使用 `_read(ctx)` 手动推进上下文，holdout 不 `step`、不回写；
- A3 前后共用 `evaluateWithoutLearning`；
- A5 改为 `trace[index].t === index` 且 `trace.length === eventCount`；
- 新增 A0：运行前后 `life_core.js/life_run.js/life_acceptance.js` SHA256 必须一致，否则决策 `INVALID`；
- receipt 绑定 Node 版本、可执行文件、平台、训练/留出/旧/新切片 SHA256。

仅做 `node --check` 语法核验，未运行模型。修复后 harness SHA256 为 `7368b7c907b2808baffb9657d2009d30f36118893a3e3c4ce57419ab91218a51`；当时 core SHA256 已漂移到 `a2722021dae5bb1615e8d6f1c2dfd024302c7ccae84f3c2178101bc210bd3c74`，因此未来任何运行必须先让源码稳定，再由 A0 判定。旧无效 harness 保存在 `evidence/life_acceptance_before_measurement_fix.js`。

## 8. 修正后首次受控验收（未再重跑）

源码稳定后运行 `node impl/life_acceptance.js`，日志 `evidence/life_acceptance_controlled_run1.log`：

- A0 PASS：运行前后 source SHA 全一致；
- A1 FAIL：model **5.594467**，bigram **4.965922**，门 **4.465922**；
- A2 PASS：commits=1，layers=[0,1]；
- A3 PASS：regression **0.077735**；
- A4/A5/A6 PASS；
- 汇总 **6 PASS / 1 FAIL，decision=REJECT，EXIT=1**。

绑定哈希：
- core `0a56da6b20a01fb4383f615748fa429a7e821a46ee5468d00342f50b5885b95f`
- run `7c40593d6b9b87d7b92af1406dd175371fc0833cc630da165df0c7ba64d26698`
- acceptance `07562070040d6583520440f46b49d10aa268a84da5d8280430a723fb6beebd6a`
- Node `v26.5.1`，Windows x64。

这是修正尺子后的同版本受控负结果：A1 能力门失败，不能归因于留出泄漏或源码漂移。按预注册规则不调参、不改判据、不重跑。
