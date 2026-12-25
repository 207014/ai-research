---
id: know-ws-xiaomeng-runtime-architecture
title: 新版小梦运行时架构：五栏接线契约、唯一入口与两套学习栈的隔离
type: knowledge
status: active
created: 2026-11-02
updated: 2026-11-02
summary: 一个单主体、器官可热插拔的具身学习运行时（`src` 约 126,365 行 Python，tests 约 89,315 行 / 3,363 个测试函数）。核心是九栏接线契约（每栏写明生产者/消费者/持久化/失败语义）、唯一 CLI 入口的 4 个子命令、以及 active/shadow/legacy 三模式。仓库里实际存在**两套学习系统**（旧 neural/learning 栈 vs 新 brain_kernel 栈）并用测试钉死双向零导入。
tags: [小梦, 架构, 运行时, 契约, 脑核, 热插拔]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-项目详解-20261003.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "新版小梦-项目详解-20261003.md 全文 528 行读完（§0–§13）；原文已逐字保留在 code/ws-xiaomeng-docs/"
deletion_readiness: partial
what_would_be_lost: "原文已逐字保留；本卡内联了契约表、入口、子系统行数与隔离机制，但 §8 的 49 个脚本逐个清单与 §9 的开放问题清单细节未逐条搬入。"
salvaged_code:
  - path: code/ws-xiaomeng-docs/新版小梦-项目详解-20261003.md
    source_path: C:/Users/<user>/Documents/deepseek-harness/default-workspace/新版小梦-项目详解-20261003.md
    source_sha256: 4cd44fc99226aa93d729d9f88220247a93e33b19c281653dddabd475fc2775be
    copied_at: 2026-11-02
relations:
  - type: evidence_for
    target: proj-ws-xiaomeng-docs
    evidence: "该文档 :3-6 自述只读调研（未修改、未运行训练），:445-455 明确区分「我亲自核验」与「仅为项目文档自述」"
  - type: reused_in
    target: know-ws-xiaomeng-g-ladder-status
    evidence: ":151-179 的 G0–G11 与 M0–M7 表是该卡的主要来源之一"
  - type: depends_on
    target: dec-ws-keep-negative-evidence
    evidence: ":20「接口、节点增长、单元测试、遥测都不等于学习或 通用智能」与该决策的「不可静默」同源"
---

## 结论

**1）九栏接线契约（每栏四要素：谁生产 / 谁消费 / 持久化 / 失败语义）**（`项目详解:139-149` 原表要点）：

| 器官 | 生产者 | 消费者 | 失败语义 |
|---|---|---|---|
| `ObservationContract` | 热插拔 organ/body | 内容编码、CTM、证据链 | 缺帧/过期/身份不明 = UNKNOWN 或拒绝，**不补造** |
| `ContentRepresentation` | ContentEncoder + 稀疏扩张 | CTM、读出、记忆、信用 | 维名/来源/单位不一致 = **整周期拒绝** |
| `ThoughtTrace` | CTM 工作区 | 动作读出、信用、回放 | tick 不连续/未重读输入/超预算 = **失败闭合** |
| `ActionPreference` | MBON + DAN − APL | Drive / ActionGate | **只改排序不算能力，须观察实际派发** |
| `OutcomeEvidence` | 身体 after + 独立验证器 | 价值、记忆、信用、生长 | 四种状态（VERIFIED/FAILED/INCONCLUSIVE/UNKNOWN）**不互换** |
| `TeachingSignal` | 身体锚定价值 | 读出与结构可塑性 | 未独立验证/越界/目标为空 = 拒绝 |
| `EligibilityTrace` | CTM tick + 动作身份 | 参数/结构更新 | 不能归因到具体 tick/边 = **只留观察，不学习** |
| `StructuralProposal` | 长期信用与生长策略 | 图事务 | 无 support/holdout/成本/回滚 = 不提交 |
| `CheckpointManifest` | runtime + brain kernel | restart/acceptance | 不一致 = **回滚 previous-best，不静默降级** |

**2）唯一入口**（`:187-205`）：`runtime/cli.py` 只有 4 个子命令——`doctor`（只报告器官健康，不启用动作）、`controlled-desktop`、`accept`（**只读**验收权威）、`live`（唯一连续主体循环）；`production`/`train` **已停用**并提示改用 `live`。
关键默认值：`--environment` 默认 `screen-teaching`；`--brain-kernel-mode` 默认 `active`（`active` = 脑核是唯一候选/选择来源并派发；`shadow` = 跑但不派发不教学；`legacy` = 脑核之前的旧运行时）；`--action-grant PATH` 是**唯一动作权限来源**，没有它就没有 live 派发授权，**没有 `--allow-all`、没有默认授权**。

**3）环境热插拔机制**（`:239`）：`runtime/environment_registry.py` 里主体层**没有任何环境名**——它扫描 `xiaomeng.environments` 每个子包，找声明了 `production_body` 的包并导入登记；未知环境/登记冲突/导入失败一律抛错，**绝不退回另一个环境、绝不静默跳过**；多于一个声明默认环境时拒绝猜、直接失败闭合。

**4）两套学习系统与隔离**（`:309-322`）：旧 `neural/learning/core` 栈（`neural/growth.py` 13,045 行、`learning/adaptive_core.py` 4,832 行、`core/p1_ledger.py` 3,275 行）与新 `brain_kernel` 栈并存；`test_brain_kernel_legacy_separation.py` 钉死**双向零导入**（生产宿主除外）。早期默认路径走旧栈，而**所有 pos0 读数都来自非默认的脑核路径**；M6 之后 CLI 默认改为 active。多个旧模块的 docstring **自述**为 "NOT a production E2E path / CANDIDATE / INFRASTRUCTURE_ONLY / NOT evidence of 通用智能"（`:316-318`）——这是刻意的诚实标注，读时要区分「基础设施切片」与「生产能力」。

## 成立条件与边界

- **代码规模（只读统计）**：`src` ≈ **126,365** 行 / 14 个子包；`tests` ≈ **89,315** 行 / **3,363** 个 test 函数；最大文件 `runtime/production.py` **20,125 行**、`neural/growth.py` 13,045 行。
- **设计文档与落地不一致是常态**：设计图里的 `thought_state.py` / `synchronization.py` / `recurrent_workspace.py` / `modulation.py` / `persistence.py` **并不存在**，对应能力分散在 `liquid_thought.py`、`structural_plasticity.py`、`eligibility_store.py`、`value_modulation.py` 里（`:273`）——**以源码为准，不要按设计文档找文件**。
- **不在检出里的东西**：`reports/`、`debug-run/`、`归档/` 在当前检出中不存在，但 `AGENTS.md` 仍引用 `reports/*/numbers.txt`（`:59, 464`）；`data/` 与 `reports/` 都被 `.gitignore` 排除，克隆仓库不会得到它们（`:468`）。
- **回归门禁的真实状态**：历史上全量约需 70 分钟，近期一次全量分诊只跑了前 12%（64 项）零失败即停；16 个 skip 的原因是"缺数据根"（`:375-376`）。

## 证据

- 主循环的旧/新分叉点（`:211-219` 原文）：
  ```python
  provider_mode = self._brain_kernel_candidate_provider is not None
  if provider_mode:
      ...  # 脑核：候选 → 读出 → 派发
  else:
      intent = self._selector(logical_tick, self._subject_core)  # 旧 Drive 选择器
  ```
  M6 之后 `ProductionRuntime.run(steps)` 被明确限定为 legacy：active/shadow 会在 boot 前抛 `BrainKernelAdapterError`，**防止"声明 active 实际走旧 controller"的假接线**（`:221`）。
- 屏幕 body 当前**返回空候选并 abstain**（`screen/production_body.py:808-824`）：因为 click/button 作用于操作系统当前光标，而项目还没有光标 affordance/锁定合同，返回只有 button 的清单会让一个 action id 对应多个物理含义；空候选被定义为正常 abstain（回滚 producer/捕获游标、不派发、不写教学/误差、不递增 crash）（`:226`）。
- 因果括号：after 帧必须与 before 帧在同一捕获流里满足 `before.value <= dispatch.value < after.value`（用传输层自己的到达计数器）（`:297`）。
- 一句话总结（`:524` 原文）："单主体、证据治理、器官可热插拔的具身学习运行时"。

## 反例 / 已被证伪的相关说法

- **「它是个游戏项目」**：不是。源码里 27 处 `game`/`游戏` 命中**全部是显式排除**（如 `core/environment_adapter.py:24`、`environments/screen/production_body.py:263` 的 "no game knowledge."）；`AGENTS.md` 第一条铁律禁止任务/游戏/设备/领域专用行为（`项目详解:12-19`）。
- **「调用了同一个运行时类就等于单一主体」**：不够——项目自己要求「完整 runtime 里同一条因果身份串起观察→…→恢复」才算证据（`:48`）。