# 组合门逐表达式错误归因独立核验（2026-11-27）

> 结论：run7 的 100 个观测错误全部发生在模型预测与真实组合真值一致的情况下；组合执行错误 0。低准确率与注入的 5% 噪声/小样本一致，不是训练或组合机制失败证据。run7 Overall FAIL 仍有效，不能改判 PASS 或外推真实组合。

## 1. 四方身份

- 组合工具 SHA `4249b936a2b82fa996cccf6285627f2aa5fe2b8c1a344a343b3922f96c312463`。
- run7 日志 SHA `7bb64b507f240f781add6d11c4ba806557b9218cc9a8ae4cfaef16ec10d2eb1c`。
- 错误分析工具 SHA `0e03e5d130c120979a4140f3fd8695dff16933161741a0ee77dfc0d54979b2e2`。
- 错误分析日志 SHA `aaed134b85effd0f8e1c7713c888f9d9ee3f17b665e979f7396a3145fd79aa18`。

## 2. 归因逻辑核验

- run7 `detailedRowMetrics`（:225-244）保存 `truth`、`prediction`、`predictionMatchesTruth = prediction === row.truth`。
- `row.truth` 来自 `trueEvaluate(expression,binding)`（:183），是真实组合真值；`row.outcomes` 来自 `noisyOutcome`（:40-43、:184），含 5% 最终观测噪声。
- 错误分析脚本（:94-115）逐 cell 检查 `predictionMatchesTruth`；mismatch cells=0 → mechanism-attributed errors=0；总 errors=100 → noise-attributed errors=100。
- 这不是循环定义：预测真值与含噪声观测是两条分开的路径，归因比较的是前者与真值，不是观测与自身。

## 3. 数值核验

- 105 个 expression-binding cells，2100 trials，100 errors；预期噪声错误 2100×.05=105。
- prediction mismatch cells=0；mechanism errors=0；noise errors=100；所有错误都发生在正确预测之后。
- seed11 A：15/180 errors，5% 噪声尾概率 .037389793。
- seed23 B：13/240 errors，尾概率 .424009675；macro gate FAIL 但 micro 227/240。
- seed73 B：15/240 errors，尾概率 .223267954。
- 逐表达式明细显示各 cell 的 `predictionMismatchCells=0`。

## 4. 判定

- 错误归因分析：**PASS**。
- run7 Composition / Overall：**FAIL 不变**。
- 对"训练问题还是训练量问题"的回答：本任务**没有组合执行错误证据**；低准确率与注入噪声/小样本一致。不能据此认定训练机制失败，也不能据此改判 PASS。
- 边界：不外推真实组合、真实语义、G2/G7、生命/通用智能。
