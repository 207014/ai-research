# Schema 宏自主增长与复用独立核验（2026-11-27）

> 结论：固定 CALL/RET 前缀编码下的无损 schema 压缩与未见替换复用 PASS；不证文法/栈涌现、开放程序归纳、真实语义、G2/G7。

## 1. 三方身份

- 源码 SHA `765b20833ea4634401aaa29c8c8aea0c7d0692cae5c6317ce788b845846b9084`。
- 预注册 SHA `63422f4c1dc9546d64eb05c67fe69ac8c35f5df7398f292296059a2dc0ce26c1`。
- run3 日志 SHA `1b25ea931428191c83e2a59e8ff3cd41a2d39855cbc8e3992574520c7a105547`。

## 2. 构造核验

- 固定 CALL/RET 前缀解析器（:69-91）：语法/栈不是学习的，边界与预注册一致。
- schema 枚举（:211-245）：遍历训练树所有单 wildcard 叶子模式，至少两个不同替换；MDL saving=occurrences×inline−(header+occurrences×call)，选最大正节省，平局无 schema。
- 选定 `(X o s3)`：5 次出现、替换 {s1,s2}；inline 12、header 16、call 7 → total 51，train inline 60 → 省 9。
- exact cache（:248-270）训练重复子树；evaluateWithPattern（:166-171）对不匹配子树递归回退到 no-macro 求值。
- 测试 s4 未见：schema 覆盖 5/5 树，每树 1 调用；exact cache 15/15 expression-binding 单元回退。
- train/test 整树与功能类不交；test outcomes 只评测。
- run2 因 evaluate 写死左复合使四算子同分作废；run3 权威。

## 3. MDL 与预测核验

- test inline 96；schema conditional 71；含 header 87 → 净省 9。
- exact cache：header 16 + 无匹配时 inline 96 = 112 → 净 −16。
- schema 与 noMacro 预测 mismatch 0：这是设计必然（instantiate 后仍用同一 atom maps/operator 求值，预注册明确不新增函数类），不是预测能力提升。
- operator leftAfterRight 5/5，似然差 >117；atom maps 全对。
- 准确率 .93–.966667；与 5% 噪声上限一致。

## 4. 判定

- Induction / Reuse / Leakage：**全门 PASS**。
- 结果只证固定前缀编码下 schema 是无损压缩 + 系统化替换复用，不证文法/栈涌现、开放程序归纳、真实语义、G2/G7、生命/通用智能。
- 不能把 schema/noMacro mismatch=0 当作"宏提升预测"，只能作为无损性检查。
