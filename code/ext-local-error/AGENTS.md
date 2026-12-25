# AGENTS — 局部误差

## 唯一项目表

```text
docs/PROJECT_ROADMAP.md
```

项目状态、证据、边界、下一 gate 只更新这一张表。  
本文件不维护项目进度，不复制表内容。

## 硬规则

```text
理论先过，再写实现/训练
不调参、不重跑碰运气
一个实现、一个名字、一份定义
不新建第二张项目表
不新增 task-specific 协议文档来替代项目表
禁止 replay / 外部记忆 / 条件触发补丁
旧 Brain3 系统/接口/工具/测试已整体归档，不再维护
进化/发育排在带界资格迹 credit 之后，不能替代 credit
```

旧系统归档位置：

```text
archive/legacy_brain3_system_2026-10-30/
archive/legacy_docs/evolution_prep_2026-10-30/
```

归档不是当前定义，不要再导入或恢复。

## 当前动作

```text
以 docs/PROJECT_ROADMAP.md 的“当前唯一动作”为准。
```

## 验证命令

```powershell
cd D:\局部误差
$env:PYTHONPATH="D:\局部误差"
python -m pytest -q tests
python -X utf8 -m brain3.architecture_guard --seal-sources
python -m pytest -q tests/test_architecture_sync.py
```
