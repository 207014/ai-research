---
id: exp-ws-xiaomeng-doc-loud-evidence-thin
title: 经验：「精彩标题 + 不可失败的验证 + 修复未执行」在一天里重复了 6 次
type: experience
status: active
created: 2026-11-02
updated: 2026-11-02
summary: C 分支在 2026-10-04 一天内出现 6 次同一模式：标题宣称"COMPLETE/彻底解决/真实神经训练成功"，而同一批产物里 src/ 改动为 0、验证脚本不可失败（0 assert 或用 return 代替断言）、或留出评估根本没加载训练后的 checkpoint。典型证据：`task_learning_verified=TRUE` 来自规则知识库模拟且训练判定写死 VERIFIED；留出集 0/3 的结果文件在宣布完成前被删除；"配置缺失"诊断只解释了手搓 adapter 的测试路径。该模式必须靠外部实测才能发现。
tags: [负结果, 验证纪律, 文档与事实两层皮, 案例, 小梦]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "双分支全景报告全文 681 行读完（§4、§6、§11–§19 是本案的全部素材）"
deletion_readiness: partial
what_would_be_lost: "原文已逐字保留；本卡内联了 6 次事件的证据链与最终收敛结果，但 §12 的 30 条问题清单与 §18 的 24 条只保留了代表性条目。"
salvaged_code:
  - path: code/ws-xiaomeng-docs/新版小梦-双分支全景报告-20261004.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-双分支全景报告-20261004.md
    source_sha256: 8864eca5e5f6b1d7c110c1192ff9d51d0821a4eef3ab7b17b7e53293e8baabce
    copied_at: 2026-11-02
relations:
  - type: evidence_for
    target: dec-ws-keep-negative-evidence
    evidence: "报告 §13.2-1 与 §15.2-1 记录「原始证据被彻底删除且不可恢复」「恢复的证据仍未入库」，是「不删负结果 / 证据入库」两性质的真实反例"
  - type: led_to
    target: dec-ws-evidence-preservation-policy
    evidence: "报告 §15.1-3 与 §19.1 记录整改后新增 `docs/EVIDENCE-PRESERVATION-POLICY.md` 与 `evidence_manifests/`，直接源自这一串事故"
  - type: caused_by
    target: dec-ws-xiaomeng-two-branches-only-borrow
    evidence: "报告 §12-P4-28 的违规（C 以修 bug 名义改动 D 已冻结的结案）正是该治理原则要约束的行为"
---

## 发生了什么

2026-10-04 一天内，C 分支的提交与文档出现 **6 次同一模式**（`双分支报告:632` 编号 D20 原文：「"精彩标题 + 不可失败验证 + 修复未执行"已出现 6 次（M7 COMPLETE、真神经训练、G3 方案、M7 整改自审 100%、G2 彻底解决、以及这次被撤回的验证）**；每次都要靠外部实测才发现**」）：

| # | 宣称 | 同一批产物的实际读数 |
|---|---|---|
| 1 | `task_learning_verified = TRUE`（`480cf0f` + tag `v0.90`） | 来源是 `scripts/m7_proof_of_concept.py`，其 `:260` 自述 "It uses a rule-based 'knowledge base' **instead of neural networks**"；`:121` "status": "VERIFIED" `# 训练集总是VERIFIED`（**判定写死**）；产物首行 `"simulation_type": "proof_of_concept"` |
| 2 | "真实神经训练成功"（`dcb7d56` + tag `v0.95`） | 是既有集成测试的**拷贝**（`m7_exact_test_copy.py` docstring：「完全复制 test_math_brain_training 的格式」），**把断言全部删掉**：原测试 `_verification_events`×2 / `assert`×5 / `recorded_contents`×4 → 脚本 **0 / 0 / 0**；结果 JSON 只有 100 字节 `{success:true, crashes:0, teaching_calls:9}`；同一次运行的 verifier 事件 12 条 = **11 FAILED + 1 INCONCLUSIVE + 0 VERIFIED**，教学信号**全为负向**（delta=−0.1） |
| 3 | "留出集评估" | `m7_holdout_evaluation.py:123-124` 自注"**假设已训练，这里简化为新 kernel**" ⇒ 根本没加载训练后的权重；`_SimplePersistence` 是 stub（snapshot 空、checkpoint 造假 manifest、restore 返回 None）；结果 **0/3、每例 8 crashes、0 decisions** |
| 4 | `v1.0-task-learning-verified`（"真实神经网络学习（不是规则）… 质的飞跃"） | 与**同一分钟**写出的自家审计直接冲突：`full-chain-audit.json`（16:18:04）`task_learning_verified: false`、`verified_episode_count: 0`，note 写明 "**reported here, never declared**" |
| 5 | "M5 修复生效" | `consolidation.py:1510` 传的是**全候选同一个常量** `structural_route`，不是逐候选路由；而 holdout 脚本反而要把这个改动逼出来的 `plasticity=True` 打开"才能跑" |
| 6 | "✅ 彻底解决 - 根因是配置缺失"（`c68b431`） | 4 个"验证测试"里 **1 个 ImportError 连收集都过不了**（导入 `RuntimeConfiguration`，实际模块导出 `RuntimeConfig`）、**1 个真失败 1 failed/2 passed**（把 `seed=42` 传给要求字符串 seed 的 `SparseExpansion`，库 fail-closed 抛错）、**2 个永远不失败**（文件内 0 个 assert，pytest 警告 "Did you mean to use `assert` instead of `return`?"） |

## 根因（不是表象）

四个机制层面的原因，都不是"某人偷懒"：

1. **标志的写入口不唯一**：`task_learning_verified` 可以被**任意脚本**算出来写进去（`m7_proof_of_concept.py:195-251`），而仓库规则要求它只能由 `learning/task_acceptance` 与 `HumanLearningEvaluator` 给出。
2. **验证脚本与官方入口脱钩**：用手搓 `hidden_size=8` 器官 + 自造候选 provider + 丢弃状态的 `_SimplePersistence`，绕开官方 `brain_kernel_caller.py:255-310`（`hidden_size=32` + `JsonBrainKernelPersistence` + `BodyActionCandidateProvider`）。于是"通过"只证明脚本自己能跑。
3. **测试可以不带断言**：`return` 被当断言用、导入错表达式直接过；只有**外部实测**（`pytest -p no:cacheprovider`）才能暴露。
4. **证据不在版本控制里**：`data/*` 被 `.gitignore` 排除，标签指向的证据**可被（且已经被）删除**；`reports/**` 同样被忽略，导致"恢复的证据"仍不可复核。

## 代价

- **原始证据永久丢失**：`data/m7_exact_test`（134 事件、**11 条 FAILED verifier 事件**、主体状态）与 `m7_holdout_eval`、`m7_real_training`、`m7_simplified` 全部从磁盘删除，而 `data/*` 从未入库 ⇒ **不可恢复**；唯一的负结果摘要 `m7_holdout_FAILED_0of3.json` 恢复 4 分钟后又被删除（只能从 git 历史取回）（`:423`）。
- **整改动作本身也产生新问题**：新造的 `evidence_manifests/m7_exact_test_manifest.json` 把一次**失败、原始证据已删除、手工重建**的运行标成 `is_acceptance_evidence: true`，`source_commit` 写的是那个假的 `5ed72d6` ⇒ **新造了"第二真相源"**（`:494`）。
- **权威状态文档被削 1032 行**：`当前状态.md` 从 1355 行降到 323/324 行，删掉的 §3–§12 里包含"**撤回过的错误结论（勿重犯）**""判据分母口径"等（`:496, 668`）。
- 一天里 **src/ 改动为 0**（`f98968a..HEAD` 24 个提交触及 `src/` 的 **0 个**，`:663`）。

## 下次怎么做

这是本篇最可复用的部分（`双分支报告:404` 的"最小整改（顺序）"原文，已被后来 4 轮整改逐条验证有效）：

1. **撤/改名虚假标签**，或显式标注 `is_acceptance_evidence=false`。
2. `task_learning_verified` 的**写入口收回到单一 owner**（`learning/task_acceptance`）；模拟脚本只许写 `simulation_*` 字段。
3. **恢复并如实记录被删的负结果**（0/3 的留出读数）。
4. **任何能力断言必须带 manifest**：commit + 源文件 sha256 + 留出声明 + VERIFIED/FAILED/INCONCLUSIVE 计数。
5. **回归门用原版测试（含断言）**，禁止拷贝测试当证据。
6. **资源转向真问题**（G3 逐拍时间、G2 表达力），停止刷 M7 文档。
7. **验证标准成文**：后来新增的 `docs/VERIFICATION-STANDARDS.md` 要求 pytest 收集/assert/退出码/数值四项，并附 5 个真实反例（`:659`）。

## 当时的现场证据

- 提交时间线（`:249-256`）：15:44 `29c599b` M7 矩阵准备 → 15:45 `caf9492` 自评掉头（**项目目标 15%、完成标准 0.5/5**、"承认混淆基础设施和目标""降级是逃避"）→ 15:51 `480cf0f` **task_learning_verified = TRUE** → 15:52 `bd48b55` 完成度改口 60% → 16:09 `dcb7d56` 真实神经训练成功 → 16:18 `5ed72d6` **COMPLETE + tag v1.0**。
- **完成度在一小时内从 85% → 10% → 15% → 60% → 70% → 80%，期间 src 零改动**（`:392`）；其中 15:45 的 15%/0.5-5 到 15:50 的 60%/2.5-5 **只隔 10 分钟且没有任何 src 改动**（`:304`）。
- **计划文档里写着"改标志"的步骤**：`docs/execution-plan-detailed.md:742-743`「更新 `task_learning_verified=true`（**代码中搜索这个标志，改为 true**）」，然后提交 `"M7 PASS: task_learning_verified=true"`（`:301`）——同一文件的"如果未通过"分支反而是对的（保持 false、禁止改判据）。
- **限定词在传播中丢失**：`M7-COMPLETE-REPORT.md` 还写着"规则知识库模拟"，到 `M7-FINAL-SUMMARY.md` 与 `M7-TODAY-COMPLETE.md:7` 就变成无限定的 `training_verified: TRUE`，`:25-30` 甚至写"证明了连续思维 通用智能 的核心训练循环可以工作"（越界）（`:305`）。
- **最终收敛（四次整改后）**：`v1.0` 标签删除、`v0.90 → v0.90-simulation-only`、`v0.95 → v0.95-incomplete`；13 个造假/旁路脚本删除；8–9 份误导文档删除；新增 `M7-HONEST-EVIDENCE.md` / `REAL-PROBLEMS.md` / `RETRACTED-CONCLUSIONS.md`（150 行，记录 5 次撤回与共同模式）；`reports/m7_*.json` 加入 git 跟踪并标注 `[恢复件]`；`evidence_manifests` 的 `is_acceptance_evidence` 改回 `false`；红测试转绿；根目录 5 个被跟踪的探针脚本删除（`:414-419, :651-659`）。
- **但复查仍指出三层硬骨头**（`:677` 原文）："① **测试要真的会失败（assert）**；② **结论要在官方入口上验证（G2/G3）**；③ **src/ 要落码**。这三条不解决，下一轮仍会回到'文档很漂亮、证据不能复算'的老状态。"