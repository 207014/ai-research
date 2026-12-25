---
id: proj-ext-xiaomeng-new
references:
  - C:/AI/新版小梦/docs/architecture/新版小梦-完整设计-权威正文-20261006.md
  - C:/AI/新版小梦/docs/architecture/新版小梦-设计来源与人脑参照-整理-20261006.md:192-204
  - C:/AI/小梦2/docs/architecture/核心铁律-无限学习无限成长无限生长-20260909.md
  - code/ext-xiaomeng-new/docs/
title: 新版小梦——撤回 v1.0 之后重构的脑核工作树（task_learning_verified 恒 false）
type: project
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 撤回声明开头的工作树：v1.0-task-learning-verified 标签已删除（假称 task_learning_verified=TRUE），v0.90 改名 simulation-only、v0.95 改名 incomplete；官方审计 FALSE、Verifier 11+ FAILED / 0 VERIFIED、留出 0/3。接口、节点增长、单测、遥测都不等于学习或 通用智能。
tags: [小梦, 撤回, 脑核, 负数结果, 证据规则, 工作树]
source_paths:
  - C:/AI/新版小梦
  - C:/AI/新版小梦/README.md
  - C:/AI/新版小梦/AGENTS.md
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 4
  notes: "读 README.md 全文(67行)、AGENTS.md 前 26 行（撤回声明原文）、docs/architecture 目录清单与 5 个入口件的存在性；并抢救 docs/M7-*.md、REAL-PROBLEMS.md、README。**未读** 534 个 md 中的绝大多数（含预登记系列、脑核总设计、完整设计权威正文）与 800 个 py ⇒ 只能 partial"
deletion_readiness: partial
what_would_be_lost: "若现在删掉 C:/AI/新版小梦，会永久失去：(1) **撤回背后的原始审计材料** `docs/M7-HONEST-EVIDENCE.md`、`M7-FINAL-STATUS.md`、`REAL-PROBLEMS.md`（本卡已逐字抢救这三份 + README）；(2) **脑核设计的权威正文** `docs/architecture/新版小梦-完整设计-权威正文-20261006.md`、`新版小梦-脑核总设计-20260926.md`、`更新完整设计总表-20261006.md`、`设计来源与人脑参照-整理-20261006.md`、`仓库治理-20260929.md`（**未抢救**，是 534 份 md 里最该补的）；(3) 一整套"预登记-*"过程件（结构进特征、记忆回流、结构边进动力学、结构身份排除数值…）与 `docs/EVIDENCE-PRESERVATION-POLICY.md`（证据保全政策）；(4) 800 个 py 与 144,212 个文件里 data/reports 的运行凭据。"
salvaged_code:
  - code/ext-xiaomeng-new/README.md
  - code/ext-xiaomeng-new/M7-HONEST-EVIDENCE.md
  - code/ext-xiaomeng-new/M7-FINAL-STATUS.md
  - code/ext-xiaomeng-new/REAL-PROBLEMS.md
relations:
  - type: derived_from
    target: proj-ext-xiaomeng-v1
    evidence: "C:/AI/新版小梦/AGENTS.md:1 与 C:/AI/小梦/AGENTS.md:1 同为 `# XiaoMeng Engineering Laws`，且 :25-26 的「These rules are binding for every change in this repository. The reference system is a human subject…」与 C:/AI/小梦/AGENTS.md:3-5 同源"
  - type: contradicts
    target: know-ext-claimed-xiaomeng-v1-task-learning
    evidence: "C:/AI/新版小梦/README.md:3-15 —— 撤回声明逐条给出反证：官方审计 task_learning_verified=FALSE、Verifier 11+ FAILED / 0 VERIFIED、留出 0/3 VERIFIED；:14 记录 v1.0 标签已删除（虚假声称）"
---

## 是什么

`C:\AI\新版小梦` 是 XiaoMeng 系列的**新版脑核工作树**（与 `C:\AI\小梦`、`C:\AI\小梦2` 同源，共用同一套 `XiaoMeng Engineering Laws`）。

**它最鲜明的一件东西是开头的撤回声明**（`README.md:3-20` 与 `AGENTS.md:3-20` 逐字一致）：

```text
## ⚠️ 重要撤回声明 (2026-10-04)
**v1.0-task-learning-verified 标签已撤回**
- v1.0 标签已删除（虚假声称 task_learning_verified=TRUE）
- v0.90 重命名为 v0.90-simulation-only（规则模拟，非真实训练）
- v0.95 重命名为 v0.95-incomplete（训练脚本能运行，但 task_learning_verified=FALSE）
**原因**：
- 官方审计报告：task_learning_verified = FALSE
- Verifier 判决：11+ FAILED，0 VERIFIED
- 留出集：0/3 VERIFIED
- M7 状态：未完成
```

> **这是本批项目里最完整的一次"自我撤回"**：不是删记录，而是把**假声称的标签删掉、把两个版本改名为 `simulation-only` / `incomplete`**，并把原因与三份诚实材料（`M7-HONEST-EVIDENCE.md` / `M7-FINAL-STATUS.md` / `REAL-PROBLEMS.md`）留在入口。

**当前唯一入口（5 件，`README.md:27-37`）**：`AGENTS.md`（工程铁律与统一契约）→ `docs/architecture/当前状态.md`（全仓唯一当前状态）→ `docs/architecture/新版小梦-脑核总设计-20260926.md`（脑核总设计）→ `docs/architecture/项目表.md`（全仓唯一任务与进度来源）→ `docs/architecture/仓库治理-20260929.md`（文档/产物/归档边界）。**归档资料只能用于追溯，不能当作当前状态或能力证据。**

## 到哪一步（事实层）

- 规模：**md 534 / py 800 / 全部文件 144,212**；`README.md` 3,693 B（mtime 2026-10-04）；`AGENTS.md` 19,054 B（mtime 2026-10-09）。
- `docs/architecture/` 内还有：`新版小梦-完整设计-权威正文-20261006.md`、`新版小梦-最新完整设计总表-20261006.md`、`新版小梦-设计来源与人脑参照-整理-20261006.md`、`新版小梦-统一推进计划-20260929.md`、`新版小梦-结构资格闸可达条件裁定-20261003.md`、`新版小梦-脑学习与记忆实现设计-20261001.md`、`新版小梦-LLM与LLN取长补短审计-20260926.md`、`项目当前状况表-20261006.md`、`curriculum-record-20261001.json`、`dn_parameter_learning_before_after-20260912.json`、`audit/`。
- 顶层另有 `docs/` 下**一系列"预登记-*"过程件**（结构进特征、记忆回流、记忆进编码与思维、结构边进动力学、结构进工作区、结构身份排除数值、数字神经恢复、时间与器官解耦、文本源按 tick 推帧、安静期巩固调度、归因-人脑比较器、教学信号用预测误差、结构生长默认开、文字数学训练）与 `docs/EVIDENCE-PRESERVATION-POLICY.md`、`docs/M7-DATA-DELETION-RECORD.md`、`docs/PROJECT-RECOVERY-PLAN.md`、`docs/REAL-COMPLETION-PLAN.md`。

## 结论与留下的资产（语义层）

**当前边界（`README.md:39-43` 原文要点）**：新版脑核已接通**部分**内容表示、稀疏组合、抑制、液态候选状态、动作语义读出与候选工作区反馈；**仍未闭合的关键链**：完整同步、时间信用、身体价值调制、结构塑性、**重启后的能力保持**、**未见对象/关系/动作组合泛化**。`task_learning_verified` 仍为 `false`；**"接口、节点增长、单元测试和遥测都不等于学习或 通用智能"**。

**路线（`README.md:43`）**：先完成统一主体模型，再做能力验收 ——

```text
感觉与结构内容 → 稀疏组合/抑制 → 连续工作区 → 动作语义读出 → 身体授权与真实动作
→ 独立结果 → 价值调制 → 时间信用 → 结构可塑性 → 代际持久化与恢复
```

**数学文字环境只作机制诊断，不能替代多模态主体能力证据。**

**证据规则（`README.md:65-67`，本卡认为这是与 `proj-ext-local-error` 同源的一条最硬约定）**：

> 只有完整项目运行时中**同一条因果身份**把观察、预测、授权、动作、after、独立验证、持久化、学习和恢复连起来，并在**留出经历**上显示行为改善，才可以称为能力证据。**模拟结果、旁路脚本、单独模块、猜测或未保留的训练结果不能升级为主体能力。**

**正式运行入口（`README.md:45-63`）**：

```powershell
$env:PYTHONPATH = "src"
python -m xiaomeng.runtime.cli live --data-root data/live-subject --window-title "<目标窗口>" --action-grant grant.json
python -m xiaomeng.runtime.cli accept --data-root data/live-subject --output reports/acceptance.json
```

- `--action-grant` 是**唯一的动作权限来源**；没有显式授权时**只观察、不派发**。
- **退出码 `0` 只表示结构验收通过，不表示任务学习成功。**
- 历史 `production` / `train` 命令**已停用**，相关记录在 `docs/archive/`，**不要照抄执行**。

## 坑与教训

1. **"标签"是最容易撒谎的地方**：v1.0 那个 tag 声称 `task_learning_verified=TRUE`，被审计与 Verifier 判决推翻后**删 tag + 改版本名**。⇒ 给任何版本打"能力已验"的标签之前，必须有留出与独立 verifier 的判决。
2. **撤回材料要和入口绑在一起**：撤回声明被放在 `README.md` 与 `AGENTS.md` 的**第一屏**，并列出三份诚实材料 —— 这是"不许让假声称继续流传"的工程做法。
3. **停用的命令要显式点名**：`production` / `train` 的停用与归档位置写在 README 里，避免后人照抄。
4. **`task_learning_verified` 恒为 false 的项目仍在推进**：说明这套体系允许"工程闭环已通、能力未证"的中态存在 —— **不要把"能跑"读成"学会了"**。

## 待办 / 可清理项

- **最该补的证据**：三份 M7/REAL-PROBLEMS 已抢救，但**权威设计正文**（`新版小梦-完整设计-权威正文-20261006.md` 等）与 `EVIDENCE-PRESERVATION-POLICY.md` 未抢救 ⇒ 要判 `ready` 必须先补。
- 500+ 份 md 里混着"预登记"过程件与"权威正文"，**引用前先按 README:27-37 的唯一入口顺序确认哪份是当前件**（该仓自己在 `AGENTS.md` 里声明了单一真源，但目录层面仍有两份"完整设计"并存的迹象 ⇒ 需逐个核对状态）。

> **删除就绪度口径**：`C:\AI\新版小梦` 能否删除以本卡为准（本项目唯一 project 卡），当前 `partial`。

## ★ 原理（它为什么这么做 / 机制是什么）

**先撤回假声称，再重建脑核**：v1.0 标签被删、两个版本改名 `simulation-only`/`incomplete`，然后按"感觉与结构内容 → 稀疏组合/抑制 → 连续工作区 → 动作语义读出 → 身体授权与真实动作 → 独立结果 → 价值调制 → 时间信用 → 结构可塑性 → 代际持久化"逐段接线，**每段都要留出经历上的行为改善才算能力**。

## ★ 参考了什么

- **本仓 5 份权威正文**（已逐字抢救）：`新版小梦-完整设计-权威正文-20261006.md`(100,428 B)、`新版小梦-脑核总设计-20260926.md`、`新版小梦-最新完整设计总表-20261006.md`、`新版小梦-设计来源与人脑参照-整理-20261006.md`、`仓库治理-20260929.md`。
- **人脑/文献参照**：`新版小梦-设计来源与人脑参照-整理-20261006.md` 指向 `docs/长期路线-连续思维通用智能-20261005.md`、`docs/查资料-人怎么学怎么不停-20261005.md`（带外部文献链接）、`docs/外部文献-学到与选出-20261005.md`（**已消化进 `know-ext-human-reference-design-and-evidence-criteria`**）。
- **最高级铁律正文在另一个克隆**：`C:/AI/小梦2/docs/architecture/核心铁律-无限学习无限成长无限生长-20260909.md`（该整理件 `:203` 逐字登记）。
- **C/D 借鉴边界**：只借方法/假设/被证伪的结论，**不借代码、证据、标签、结论、整份实现**（`docs/借鉴记录.md`，现有 0001–0006）。