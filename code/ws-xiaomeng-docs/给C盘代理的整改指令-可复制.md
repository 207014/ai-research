【C 盘整改指令 · 2026-10-04 18:00 复核版】

你已经在一小时内修掉了大部分 P0/P1（reports 入库、恢复件标注记、manifest 改 false、红测试转绿、5 个探针脚本与孤儿文件清理、DEPRECATED 补齐、RETRACTED-CONCLUSIONS 与 VERIFICATION-STANDARDS 成文、PROJECT-STATUS-MASTER 标 DEPRECATED、误导提交索引）。
以下是 18:00 现场复核后**仍然存在**的问题。请逐条处理，**不要用新文档代替修代码**。

━━━ A. 必须先修（P0）━━━

A1. src 仍然是 0 行改动。
  事实：git log f98968a..HEAD -- src = 30 个提交、0 个文件；git diff --name-only f98968a..HEAD -- src 为空。
  要求：本轮至少一处 src 改动，且必须绑定某条判据（不是格式化、不是注释）。
  完成判据：git diff --stat f98968a..HEAD -- src 非空，并给出该改动的失败停测试。

A2. 测试仍然不能失败。
  事实：tests/integration/test_g2_observation_discrimination.py 有 3 个测试，但只有 1 个 assert + 1 处 sys.exit；你在 docs/P0-2-TEST-VERIFICATION-INCOMPLETE.md 里已写出"需要的修复"，但还没写进代码。
  要求：把 assert 补进测试文件；每个 test 结束时必须能因数值不符而失败；不得用 print/return 当判定。
  完成判据：贴出 python -m pytest tests/integration/test_g2_observation_discrimination.py -q -p no:cacheprovider 的原始输出；并**故意把某个阈值改坏一次**，贴出那次变红的输出（证明测试真的会失败）。

A3. 全量套件没有一次跑完的记录。
  要求：跑一次全量并保留原始日志（可用 -p no:cacheprovider），把"通过/失败/卡死"的真实情况贴出来；若仍卡在 1%，定位到具体测试并记录。
  完成判据：给出 pytest -q 的结尾统计或卡死点。

A4. G2 根因未在官方入口验证。
  事实：brain_kernel_structured_content 只存在于 ProductionRuntime（production.py:3319/11266/21003），官方入口 runtime/brain_kernel_caller.py:255-310 没有该参数。
  要求：从官方入口或 ProductionRuntime + 真实 body 跑一次对照：structured 开 / 关，报告 discrimination 数值与判定。
  完成判据：命令 + 原始输出 + 对照表；结论只能写"已验证 / 未验证"，不得写"彻底解决"。

A5. G3 没有可运行的验证。
  要求：先写一条能失败的集成测试（判据：同一 cycle 内逐拍 delta 若相同即判负），**再**改 EventDeltaSource（或明确记录为何当前设计做不到）。
  完成判据：测试存在且当前为红，或给出失败停记录。

A6. f98968a 的 structural_route 改动没有留出路径测试。
  要求：为 episodes/consolidation.py 的 _evaluate_holdouts（改动在 :1510）加测试：plasticity 关时逐位不变；开时能区分"有边/无边"候选。
  完成判据：测试存在且能失败（贴红→绿两次输出）。

A7. 原始证据不可恢复。
  要求：别再声称"证据已保留"。在 reports/ 两份恢复件里写死"原始产物已于 X 时间删除、本文件为重建/注记副本"；把 docs/EVIDENCE-PRESERVATION-POLICY.md 改成可执行规则（.gitignore 放行要覆盖实际落盘路径，不能只放行 reports/m7_*.json）。

A8. C 侧没有任何可复算的能力证据。
  要求：本轮不要再宣布任何能力级结论，只允许"过程/假设"级结论。

━━━ B. 结构与一致性（P1）━━━

B1. evidence_manifests/*.json 与仓库合同不一致：缺 subject_id、sources[].sha256、留出声明。要么改成 src/xiaomeng/evaluation/manifests.py 的格式，要么写明"这是什么、不能用于什么"。
B2. .gitignore 只放行 reports/m7_*.json：改成按目录/模式放行，避免下次再丢证据。
B3. docs/architecture/当前状态.md 只剩 325 行，缺 §3–§12（1032 行）。从 git 历史取回：
      git show 8097d73:docs/architecture/当前状态.md
   或在该文件顶部明确写"以下章节迁至 X / 已删除，原因 Y"。
B4. 引用已删产物 22 处：统一加"（已删除，见 RETRACTED-CONCLUSIONS.md）"。
B5. docs/*.md 从 43 涨到 46：本轮禁止新增文档（撤回/标准类除外），其余合并进既有文档。
B6. v0.85-infrastructure-only 标签正文写"M0-6 基础设施完成"，与 G7 未达成冲突：加勘误说明（不改历史提交）。

━━━ C. 治理（P2）━━━

C1. 建立 docs/借鉴记录.md：写清从 D 借了什么（只借方法/模板，不借证据与代码）、怎么改、怎么自证；并把已发生的三次越界写进去：把 mechanism_inert 当 bug 修、把 D 的 0→1 当自己的证据、单方面删除共享状态文档内容。
C2. 更新 docs/两分支完整状况对比.md（现在还写"最新提交 cc1cc5c"、M2 50%/M3 60%/M4 70%），只做索引，不合并。

━━━ D. 交付格式（必须照这个回）━━━

逐条给：编号 → 状态（已修/部分/未修）→ 改动文件与行数（src / tests / docs 分列）→ 复算命令 → 原始输出片段 → 证据路径 → 剩余不确定。
禁止出现"✅ 完成 / 彻底解决 / 质的飞跃 / 验证通过"这类字样，除非后面紧跟复算命令与真实读数。

━━━ E. 全局红线 ━━━

1. 不写 task_learning_verified（只有 learning/task_acceptance 能产出）。
2. 不删任何运行根、不删负结果。
3. 不引用不存在的文件/脚本/命令（引用前逐个 ls）。
4. 不手搓 adapter / 候选 provider / 持久化 来做端到端结论。
5. 失败后不改条件、不换任务、不改判据阈值。
6. 只借鉴 D，不合并、不搬运代码与证据。
