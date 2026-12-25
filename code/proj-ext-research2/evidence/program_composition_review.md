# 已学程序未见组合独立核验（2026-11-27）

> 对象：`verify_induced_operator_composition.js` + `induced_operator_composition_run5.log`。
> 结论：Composition 门 **FAIL（有效）**；Map/Operator/Prediction/MDL/Leakage PASS。不得因平均准确率或 NLL/MDL 好而把组合门包装成 PASS。

## 1. 三方身份

- 源码 SHA `1016957052a41d1a95b03597863408b22f9e2dfdd9c27bbbeab53d6cabcbd371`，一致。
- 预注册 SHA `99b513c0e86e9c1725f9d72fc15b152e3300b3042313dfbc556ca28e42914401`，一致。
- 权威日志 SHA `4e3b60cf8cbd1cf5091ce6ecd33d2afee92cfc78bee7eea556733864b82cd1c8`，一致。

## 2. 构造核验

- 原子表：只用 surface×binding 的 20 次结果估计；map 12/12 每 seed、alias 聚类纯、三程序不合并。
- 算子：4 个训练二元例含 swap/cycle 非恒等有序对；run4 因总有一侧恒等导致似然并列、tie-break 伪恢复，已作废；run5 最大似然辨识 leftAfterRight 5/5，最小 margin 389.22。
- 解释器：固定可见 continuation-stack DSL，无表达式专用分支/oracle；组合律与原子表由训练估计。
- 测试 novelty：完整 expression-binding 对均未见；A 的真子树全已见；B 至少一个真子树未见；s2 alias 不进 test。
- 基线：flat expression table、root surface、depth1 同前缀/同预算；随机基线 1/3。

## 3. Composition FAIL 核验（关键）

预注册阈值：mean TestA ≥ .94、mean TestB ≥ .94，且 **allSeedsMeetThreshold=true**。

逐 seed：
| seed | Test A | Test B | 判定 |
|---|---|---|---|
| 11 | **.916667** | .958333 | A 未过 |
| 23 | .955556 | **.938889** | B 未过 |
| 37 | .966667 | .952778 | 过 |
| 51 | .944444 | .963889 | 过 |
| 73 | .977778 | **.938889** | B 未过 |

- 聚合 mean A=.952222、mean B=.950556 虽过均值，但 3/5 seed 未过逐种子阈值。
- `allSeedsCompositionThreshold=false`，故 Composition=false、Overall=FAIL、EXIT=1 是**判据正确执行**。
- 不得通过调低 .94、挑 seed、扩大投票或把 NLL/MDL 增益替代准确率来续命。

## 4. 其他门（通过但不挽救 Composition）

- MapRecovery：PASS（12/12、alias 纯、程序不合并）
- OperatorRecovery：PASS（5/5 leftAfterRight，margin 389.22）
- Prediction：PASS（mean NLL gain vs flat .872513 / root 2.373525 / nested vs depth1 2.744862，5/5 正）
- MDL：PASS（gain .901394 / 2.363898 / 1.595868，5/5 正）
- Leakage：PASS（test 不相交、A/B 子树条件、alias 缺席、test outcomes 不入拟合）

## 5. 判定与边界

- **Composition 门 FAIL 有效**：系统化组合准确率在预注册逐种子门槛下未过。
- NLL/MDL 正收益说明组合模型有压缩/预测优势，但不能替代组合准确率门。
- 边界：固定可见树 DSL 内诱导原子表与算子律的条件测试；不证 DSL/栈涌现、开放程序归纳、真实语义、G2/G7、生命/通用智能。
- 不调阈值续命；若继续，应回理论解释"为何 3/5 seed 在未见子树上掉点"，不是加训练/改判据。
