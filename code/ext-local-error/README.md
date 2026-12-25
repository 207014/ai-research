# 局部误差

这是“局部误差 / 数字神经元 / 逆熵连续思维”方向的独立工作区。不是 Brain3 语言模型的替代副本，不接回原项目。

## 唯一状态入口

项目状态、证据、边界、下一 gate 只看：

- [项目级工作契约](AGENTS.md)
- [唯一项目表](docs/PROJECT_ROADMAP.md)

本 README 只说明目录结构和验证方式，不维护项目进度。

## 当前代码主线

- `brain3/local_error_division.py`：唯一实现 `DivisionLocalErrorField`，电导突触、连续 H、局部更新、严格 checkpoint。
  - `per_dim_conductance=True` 时，每个 H 维度有独立电导/膜电位，细胞是多区室单位；默认关闭保留旧细胞级路径。
- `brain3/architecture_guard.py`：架构锁与文档/源码同步检查。
- `tools/canonical.json`：canonical 配置。
- `tools/v5_*.py`：当前局部误差/连续状态的验收与预检脚本。
- `tests/test_local_error_division.py`、`tests/test_local_error_continuous_time.py`、`tests/test_architecture_sync.py`：当前核心测试。

## 当前活跃文档

- [docs/PROJECT_ROADMAP.md](docs/PROJECT_ROADMAP.md)：唯一项目表。
- [docs/CANONICAL_NEURON_SPEC.md](docs/CANONICAL_NEURON_SPEC.md)：术语与唯一实现口径。
- [docs/CANONICAL_CONDUCTANCE_THEORY.md](docs/CANONICAL_CONDUCTANCE_THEORY.md)：电导机制理论。

## 已归档系统

旧 Brain3 语言系统、旧接口、旧工具、旧测试、旧 checkpoint、旧架构文档、旧验收报告已整体移到：

```text
archive/legacy_brain3_system_2026-10-30/
```

更早的旧协议与旧状态文档在：

```text
archive/legacy_docs/evolution_prep_2026-10-30/
```

这些只作为历史证据，不再维护、不再作为当前定义，也不进当前测试/导入。  
不要再从归档里捡回旧任务、旧 split、旧接口或旧“下一步”。

## 硬规则

```text
理论先过，再写实现/训练
一个实现、一个名字、一份定义
不新建第二张项目表
不调参、不重跑碰运气
禁止 replay / 外部记忆 / 条件触发补丁
旧文档不作当前依据
```

进化/发育是后续加速器，但不替代 credit 机制：

```text
基因型编“机制语法”，不是参数向量
先完成带界资格迹 credit，再开 16–64 小种群
选择压必须带不学习/记答案/换世界三个对照
```

## 验证

```powershell
cd D:\局部误差
$env:PYTHONPATH="D:\局部误差"
python -m pytest -q tests
python -X utf8 -m brain3.architecture_guard --seal-sources
python -m pytest -q tests/test_architecture_sync.py
```

当前边界：

```text
局部误差神经元是唯一实现
不是 通用智能，不是语言模型
未通过 credit / 动作闭环 / ΔE 验收前，不训练、不宣称逆熵
```
