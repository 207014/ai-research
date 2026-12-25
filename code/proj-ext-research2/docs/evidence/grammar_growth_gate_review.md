# 统一文法增长门独立核验（最终修正版，2026-11-28）

> 结论：final4 的 1 正例＋5 类负例可复现；固定叶 `name` 锚与显式 CALL 重写已修正。PASS 仅限固定模式确定性五门逻辑单元测试，不证文法诱导、独立验证、未来预测、文法/栈涌现或 G2/G7。

## 1. 三方身份

- final4 源码 SHA `37a9abb7295a3cc3c344a8f0ac611b2e1a90dd8b2037f99241e5165a18bd1508`。
- 预注册 SHA `5035b61e035d8aa24e2803438ecca26d150e8b9ab4e9fbecad2a957f675e17a5`。
- final4 日志 SHA `9730dadd2921a14dbcfd3f531fdba2b8317899d7d5dee1ab3a8bb9a66c21d223`。
- 旧源码 SHA `36aaed69...`、final2/final3 日志仅留痕，不再权威。

## 2. 五门逻辑核验

- G1 唯一解析 + 重写语义保持（:139-140）。
- G2 ≥2 父上下文类、≥2 替换、每类最小支持、留一类仍成立（:141-159）。
- G3 局部功能精确一致（:163）。
- G4 验证净码 = data inline − (header16 + selection1 + compute2 + calls) > 0（:165-173）。
- G5 未来净码 >0 且 NLL 不退化（:174-176）。
- `accepted = Object.values(gates).every(Boolean)`（:186），五门同时过，缺一不可。

## 3. 正例核验

- `(X o c)`：5 次出现、上下文 {root,root.L,root.R}、替换 {a,b}；G1-G5 全 true。
- train inline 87；overhead 19；calls 62；macro 81；净省 6。
- future inline 96；calls 71；macro 90；净省 6；NLL delta 0。
- 重写 10/10 一致、局部一致 5/5、leave-one-out true。

## 4. 负例核验

| 负例 | 实际失败门 | 预期失败门 | 判定 |
|---|---|---|---|
| singleOccurrence | G2/G4 | G2/G4 | 匹配 |
| sameContext | G2/G4 | G2/G4 | 匹配 |
| functionalConflict | G3 | G3 | 匹配 |
| noTotalCodeGain | G4/G5 | G4/G5 | 匹配 |
| futureDegradation | G5 | G5 | 匹配 |

- noTotalCodeGain：header 100 → overhead 103 → macro 165，验证/未来净码 −78。
- futureDegradation：净码仍 +6，但 NLL delta +0.1 → G5 拒绝，证明码长增益不能替代未来不退化。

## 5. 与修正解析器的关系

- 旧 #225 parseAll 前缀分割 bug 已修：valid 20→148，ambiguous 0/maxParseCount1 不变；flat/stack、binary/unary、MDL crossover=6 不变。
- 本地 grammar_identifiability_review.md 已同步修正版，旧日志不再权威。

## 6. 判定与边界

- final4：**PASS**（1 正例 + 5 类负例，五门同时过；实跑输出 SHA 与日志一致）。
- 工具 correctness：固定叶已按 `name` 匹配，`(a o d)` 不匹配断言通过；重写显式生成 CALL 节点并由求值器展开。
- 边界：固定前缀编码、可见解析器、确定性纯函数、精确功能一致；不证噪声语义、文法/栈涌现、开放程序归纳、G2/G7、生命/通用智能。

## 7. 源码审计缺陷（2026-11-27）

- `leaf(name)` 返回 `{kind:"leaf",name}`（:19-21），但固定叶分支比较 `tree.surface === pattern.surface`（:71）。两者均为 `undefined`，因此任意右叶都被视为等于固定叶 `c`。
- 最小反例：`matchPattern(node(leaf("a"),leaf("d")), node(wildcard(),leaf("c")))` 返回 `"a"`，即 `(a o d)` 被误匹配为 `(X o c)`。
- 当前正负例的匹配右叶恰好都是 `c`，所以 final2 数字不受影响；将固定叶比较改为 `tree.name === pattern.name` 后，内存补丁输出 SHA 仍为 `cbf7468927b444ab5950fb81bacfce8582a6830f2e680d4a4d92ebedc1f2a243`。
- 修正结果：主会话已更新为 final4，固定叶按 `name` 匹配并增加 `(a o d)` 不匹配断言；重写升级为显式 CALL 节点。final4 输出 SHA `9730dadd...` 已独立复现。

## 8. 构效度限制（不改变五门设计）

- **G3 不是独立测量**：`observed` 默认直接等于 `expected`，只有 `options.conflict` 才人工注入不一致（:156-162）。因此正例 consistency 5/5 是恒真构造，functionalConflict 只验证“门能拒绝注入冲突”，不验证从真实上下文发现冲突。
- **G4 没有独立验证集**：`validationGain` 由 `trainTrees` 的 inline 与 macro 码直接相减（:165-168），不是过去留出验证增益；工具也没有搜索候选，`selectionBits=1` 对应预注册 M=2，但实际只硬编码一个模式。
- **G5 没有计算未来 NLL**：`futureNllDelta` 是选项参数，默认 0（:174-175）；futureDegradation 的 +0.1 为人工注入。由于 G1 要求重写全函数保持，真实无损宏的 NLL 退化与该前提不相容，该负例只测试门控布线。
- 判定口径：#226 应表述为“固定模式、确定性条件下的五门逻辑单元测试”；不能作为文法诱导、独立验证、未来预测或增长能力的实测证据。噪声/副作用门必须补真实 CI 与独立未来测量，不能复制这三个恒真/注入结构。
