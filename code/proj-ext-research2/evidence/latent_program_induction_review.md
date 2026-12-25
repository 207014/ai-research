# 无标签潜在程序归纳独立核验（2026-11-27）

> 对象：主会话 `verify_latent_program_induction.js` + `latent_program_induction_run2.log`。
> 结论：合成 query-level 潜在归纳机制 PASS；不证程序代数、未见组合、真实语义、G2/G7、生命/通用智能。

## 1. 三方身份

- 源码 SHA `5ac1cf1f13d79f1468778b9ad0aefdd8104870c7955bb223e820f9d669282827`，与回执一致。
- 预注册 SHA `0a1bd2c9fe7c49b4cec76332fcb5ac29d1f44430073ab42eeef89fe5ad8a730f`，一致。
- 日志 SHA `7b0a93e24ae9855525a20d53d59a49edeb98b27a76c38cb68a14239e7b30d46e`，一致。

## 2. 构造核验

- **训练不输入 z**：`latentLogWeights`/`latentE`（:210-231）只用 `query.x` 与 `query.outcomes`；z 仅用于数据生成（:504-510）、test hull 构造（:512-520）和评测（:539-541），不进模型特征。
- **EM 联合估计**：E 步后验（:222-231）→ M 步 `fitGate` + 责任加权程序计数（:280-302）；程序头无 Laplace 平滑（仅 1e-12 数值保护），:303-304 检查观测 NLL 单调不增。
- **三重启全报**：`makeInitializations`（:154-190）不读 z；按 train query NLL 选模（:525-528），所有 run 保留。
- **标签置换**：recovery 取两种排列 max（:539-541）。
- **统计单位**：query，不是重复 outcome；train/test 每 query 20 重复。
- **基线同参数/同 NLL 口径**：direct marginal 与 latent 均 9 参数（D=3 + 2×(Y−1)=9）；direct query NLL 为 ∏_t p(y_t|x)（:327-350），latent query NLL 为 Σ_z π_z∏_t P_z(y_t)（:210-231）。两者在同一 query-level 数据似然上比较，trainGain 合法。
- **online 公平性**：latent 用 query prefix 更新后验（:440-452）；direct 固定边际（:455-459）；adaptive 用同 query prefix counts + strength 5（:461-472）；Bayes 真参数只作 evaluator（:475-491）。
- **test 设计**：s3 元数据不进 x；test x 为同 z 训练对中点（:512-520），保证凸包内；不声称 OOD 泛化。

## 3. 数值核验

- mean recovery **1.0**；collapse rate **0**；三 restart 全报。
- train query NLL gain vs direct **580.180653303231**；同 16bit/参数+1 selection bit，MDL gain 同值。
- online NLL gain vs direct **.12540890594739632**；vs adaptive **.059227455270032106**；5/5 种子正。
- mean gap to Bayes risk **.0008456491686818612**。
- feature rank 3/3、四格交叉全非空、component mass≈.45/.55、separation≈1.67–1.83。
- 首轮 run1 因 M 步 Laplace 与未加罚 NLL 不一致导致 EM 单调失败，已作废；最终只引 run2。

## 4. 判定与边界

- Induction / SequenceFit / OnlinePrediction / Leakage：**全门 PASS（合成 query-level 子类）**。
- 不证潜在程序代数、未见组合、真实语言语义、G2/G7、数字生命或 通用智能。
- 大 trainGain 来自 query-level 共享潜在结构对重复结果的似然建模，不等同于真实任务泛化；部署 online gain 才是公平预测比较。
