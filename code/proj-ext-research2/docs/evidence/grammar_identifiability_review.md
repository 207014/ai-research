# 文法/arity 可识别性反例独立核验（最终修正版，2026-11-27）

> **最终状态**：旧 #225 的 parseAll 有前缀分割 bug，valid=20 作废；修正后 valid=148，ambiguous=0/maxParseCount=1。flat/stack、binary/unary 反例与 MDL crossover=6 不变。工具/日志 SHA 已更新。

## 1. 最终身份

- 修正工具 SHA `25a7a0101998dee99cfddf2c3cc9c5f52ddd9c2b2ff98411c8626addebe4b8b3`。
- 修正日志 `grammar_identifiability_final2.log` SHA `8e841da142e54913e762ca6de5ca3185d90bd3e839b529cd0b21dba5255ec712`。
- 旧工具 SHA `bdea551d...` 与旧日志 `grammar_identifiability.log` 仅保留过程证据，不再作为权威结果。

## 2. 前缀解析器修正核验

- 旧 parseAll 错误要求左右子树之间有 RET，导致大量合法 `CALL left right RET` 前缀流无法解析，valid=20。
- 新 parseAll（:35-50）：CALL 节点从 split=1..len−2 遍历左前缀分割，左=`tokens[1..split)`、右=`tokens[split..len−1)`，递归解析；不再要求左右之间有 RET。
- 新枚举结果：alphabet=6、长度 1..7 共 335,922；**valid=148**、ambiguous=0、maxParseCount=1。
- 主代理核验：修正后的递归与 `stream(tree)=["CALL",...left,...right,"RET"]` 的前缀定义一致。

## 3. 不变的反例与 MDL

- flat/stack：5 训练串 mismatch=0；heldout `CALL b c RET` 栈 [0,2,1] vs flat fallback [0,1,2]，2/3 绑定分歧。
- binary/unary：binary [0,2,1] vs unary alias [0,2,2]；训练 {0,1} 等价、绑定 2 分歧。
- MDL：stack=31；flat(n)=n×(3+ceil(log2(n+1)))；n=6 时 36>31 首次偏好栈。crossover 只是码长偏好，不是语法真值。
- 前提边界：固定词法、确定性纯函数、语境无关组合、受限 flat/stack 候选；不宣称普遍充要，不证文法/栈涌现或 G2/G7。

## 4. 判定

- 修正后反例/枚举/MDL：**PASS**。
- 旧 valid=20 与旧日志作废；不得再引用。
- 结论不变：训练等价不保证预测等价；MDL crossover 不是语法真值；固定编码下条件识别，不外推真实语义/G2/G7。
