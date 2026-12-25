# XiaoMeng

## ⚠️ 重要撤回声明 (2026-10-04)

**v1.0-task-learning-verified 标签已撤回**

- v1.0 标签已删除（虚假声称 task_learning_verified=TRUE）
- v0.90 重命名为 v0.90-simulation-only（规则模拟，非真实训练）
- v0.95 重命名为 v0.95-incomplete（训练脚本能运行，但 task_learning_verified=FALSE）

**原因**：
- 官方审计报告：task_learning_verified = **FALSE**
- Verifier判决：11+ FAILED，0 VERIFIED
- 留出集：0/3 VERIFIED
- M7状态：未完成

**详见**：
- [M7-HONEST-EVIDENCE.md](docs/M7-HONEST-EVIDENCE.md) - 诚实证据总结
- [M7-FINAL-STATUS.md](docs/M7-FINAL-STATUS.md) - M7最终状态
- [REAL-PROBLEMS.md](docs/REAL-PROBLEMS.md) - 真正待解决的问题

---


XiaoMeng 是一个以人脑、果蝇神经回路、CTM/LNN 和身体交互为参照的多模态主体运行时。目标是让一个持续存在的主体通过感觉、内部状态、预测、探索、行动、独立结果、记忆、学习和恢复逐步形成能力；语言只是其中一种感觉和动作通道。

## 当前唯一入口

先读：

1. [`AGENTS.md`](AGENTS.md) —— 当前工程铁律和统一契约要求；
2. [`docs/architecture/当前状态.md`](docs/architecture/当前状态.md) —— 全仓唯一的当前状态；
3. [`docs/architecture/新版小梦-脑核总设计-20260926.md`](docs/architecture/新版小梦-脑核总设计-20260926.md) —— 脑核总设计；
4. [`docs/architecture/项目表.md`](docs/architecture/项目表.md) —— 全仓唯一的任务与进度来源；
5. [`docs/architecture/仓库治理-20260929.md`](docs/architecture/仓库治理-20260929.md) —— 文档、产物和归档边界。

历史铁律原文保存在 [`docs/archive/legacy/project-operating-laws.md`](docs/archive/legacy/project-operating-laws.md)。归档资料只能用于追溯，不能当作当前状态或能力证据。

## 当前边界

当前新版脑核已经接通了部分内容表示、稀疏组合、抑制、液态候选状态、动作语义读出和候选工作区反馈。仍未闭合的关键链包括完整同步、时间信用、身体价值调制、结构塑性、重启后的能力保持和未见对象/关系/动作组合泛化。`task_learning_verified` 仍为 `false`；接口、节点增长、单元测试和遥测都不等于学习或 通用智能。

当前路线先完成统一主体模型，再做能力验收：感觉与结构内容 → 稀疏组合/抑制 → 连续工作区 → 动作语义读出 → 身体授权与真实动作 → 独立结果 → 价值调制 → 时间信用 → 结构可塑性 → 代际持久化与恢复。数学文字环境只作机制诊断，不能替代多模态主体能力证据。

## 正式运行入口

```powershell
$env:PYTHONPATH = "src"
python -m xiaomeng.runtime.cli live `
  --data-root data/live-subject `
  --window-title "<目标窗口>" `
  --action-grant grant.json
```

`--action-grant` 是唯一的动作权限来源；没有显式授权时只观察、不派发。只读验收入口：

```powershell
python -m xiaomeng.runtime.cli accept `
  --data-root data/live-subject `
  --output reports/acceptance.json
```

退出码 `0` 只表示结构验收通过，不表示任务学习成功。历史 `production`/`train` 命令已经停用，相关记录在 `docs/archive/`，不要照抄执行。

## 证据规则

只有完整项目运行时中同一条因果身份把观察、预测、授权、动作、after、独立验证、持久化、学习和恢复连起来，并在留出经历上显示行为改善，才可以称为能力证据。模拟结果、旁路脚本、单独模块、猜测或未保留的训练结果不能升级为主体能力。