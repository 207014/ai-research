# 验收记录:自适应学习参数调整（已修订）

> 历史记录，范围冻结于下述提交。2026-11-05 补充解释：本页未重新运行，不作为当前整体验收。原“已证明”表格指对应有限用例，不是整套理论或持续能力改善。后续当前事实见 [STATUS.md](../STATUS.md)，遗忘路径和回滚合同见 [FORGETTING_CONTRACT.md](../FORGETTING_CONTRACT.md)。
>
> 下文将信号/提议测试和另一份有限合同下的 ACCEPTED 记录并列；它们不足以证明“自然自适应提议在同一真实经历链中被接纳并持续改善”。当前 sustained improvement 用例已改为 REPLAY_EVIDENCE_ONLY 的负向回归。下文“max_keys 与 compact_state 未统一”也是当时状态，不是当前待办。

**日期**: 2026-11-04 撤回/修订
**范围**: 步骤2-3，使Core能基于学习效果自主提议修改experience参数
**修订原因**: 原始验收包含三处虚假结论，审查指出后已全部修正

## 撤回的虚假结论（原始版本中）

1. **自适应信号来自测试手塞**:原始`_prioritize_experience_rewrites()`读取`model["memory"]`，测试通过手工注入`{"observation":..., "prediction":..., "feedback":...}`三元组触发分支。真实学习路径根本不写这个字段，adaptive路径在实际运行中永远不生效。

2. **证书"模拟"不是真正接受**:`test_full_growth_loop_simple_pattern()`直接调用`core.rewrite_candidate(proposal)`，注释写明"simulate certificate acceptance"。这只是构造候选副本，没有经过`SeedRuntime.commit_rewrite()`的证书验证链。

3. **没有证明改善**:测试最后是`assert True`，改写毫无效果也能通过。

## 修正后实现（commit ad08562）

### 修正1:真实学习写入recent_bits

- `experience.new_state()`增加`"recent_bits":[]`字段
- `observe_evaluation()`在成功观测后把`result["bits"]`追加到`recent_bits`（保留最近32条）
- `_prioritize_experience_rewrites()`读取`recent_bits`获取预测误差信号
- **验收**: `tests/test_real_learning_feedback.py::test_core_feedback_writes_recent_bits()`验证真实路径

### 修正2:真正通过证书链

- `tests/test_certified_rewrite.py`使用`SeedRuntime.local()`+`authorize_contract()`+`commit_rewrite()`
- 实测输出:
  - `proof_kind: exhaustive-declared-finite-domain`
  - `strict_improvement: True`
  - `keep_bounds: ["0","0"]` 对 `rewrite_bounds: ["249994361/250000000","249994361/250000000"]`
  - `verification_steps: 14`
  - `status: ACCEPTED`
  - Core `state_digest`在接受后真正变化

### 修正3:明确测试只验证结构，不声称改善

- `test_full_growth_loop_simple_pattern()`只验证"找到experience/learning/parameter proposal且能构造候选"
- 注明"Actual certificate acceptance tested in test_certified_rewrite.py"
- 不再包含`assert True`作为成功标准

## 当时用例报告的有限结果

| 能力 | 验证方式 | 证据质量 |
|---|---|---|
| `observe_evaluation`写入`recent_bits` | 直接测试真实路径 | 已证明 |
| `_prioritize_experience_rewrites`读`recent_bits`生成proposals | 注入真实bits的单元测试 | 已证明 |
| `SeedRuntime.commit_rewrite`完整证书链 | integration test + ACCEPTED输出 | 已证明 |
| Core `state_digest`在接受改写后变化 | assert state_digest变化 | 已证明 |

## 尚未证明

- 自适应提议在长期经历下**持续带来改善**
- `recent_bits`信号充分区分哪种改写真正有价值
- 改写后Core在下一个周期的预测误差比改写前更低
- `max_keys`遗忘路径与`compact_state`的统一（仍为未完成项）

## 总纲检查

按docs/PROJECT_CHARTER.md的五个核心问题:

1. **单一核心**: 所有提议生成、学习、改写都在SeedCore+SeedRuntime内，无独立agent
2. **统一器官协议**: 不涉及新器官
3. **记忆/参数可自改**: experience参数改写走同一RewriteProposal路径
4. **结构不固定死**: 不固定核心，参数和图可改
5. **删掉仍是一个核心自成长**: 是

## 测试覆盖

- 全量150项测试通过（commit 837e75a）
- 真实证书接受一次：`tests/test_certified_rewrite.py`
- 正式主体step 4975未动

## 最终判断

当时分别记录了信号/提议路径与有限合同接受路径；不能将两个实验拼成自然成长链已闭合。没有证据证明自然自适应提议经真实证书接纳并在长期经历中持续改善。

不能把"证书曾接受过一次结构改写"写成"小梦已经能自主进化"。
