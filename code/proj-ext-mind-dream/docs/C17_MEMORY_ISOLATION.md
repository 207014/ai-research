> **历史档案 · 非现行入口。** 旧 C17 隔离试验设计，只用于解释对应回执；本轮不设冻结或并行人生。 唯一现行入口：[README.md](../README.md)。

# C17 经验快照与分叉隔离

日期：2026-11-18。范围：经验模型共享写入、局部 undo 记录所有权。
这是合成状态上的工程修复，不是训练、能力验收或正式保存。

## core 接线

当前 `seed/core.py` 已由集成方接入下列调用；helper 实施没有修改该文件。

```python
from seed import experience_fork

# _clone_for_eval 中，完整替换原 copy_memory if/else：
clone.memory = experience_fork.fork_memory(self.memory, copy_memory=copy_memory)

# _apply_undo 中，在读取/装回 payload 字段之前：
u = experience_fork.detach_undo(u)
```

`_apply_undo` 的 experience 分支若另保留 `dict(self.ensure_experience())`
再装回根，也是安全的；新 clone 路径已保证各副本有独立经验根。
此处撤回只恢复指定配置/程序字段，保留期间观察所得计数、buffer 和 updates。

## 调用与语义

```python
snapshot = experience_fork.freeze_model(live_model)
first = experience_fork.fork_model(snapshot)
second = experience_fork.fork_model(first)
```

`snapshot` 捕获当前边界，可反复 fork；它不是公开可写字典。
`freeze_model` 不修改 live 模型，原生 buffer 保持原类型和对象身份。
快照只复制根、mode、submodel 路径，以 `_History` 包住共享原生列表，
固定其可见长度。live 后续 append 不进入快照；fork 后续 append 产生独立块，
不会重新读取 live 列表长度。空列表同样固定在长度零。

经验模型的支持写入入口是 `observe`、`merge_equivalent`、`compact_state`，
以及根字段替换/删除。它们覆盖已发现的共享写入路径：

- observe 复制当前 mode/submodel、权重、计数表及被修改的计数行；
  score alphabet 和 program_memory 以新值发布，历史只追加自己的块。
- merge 取得独立容器与 alias 表，仅在真正合并时复制代表计数行；
  不通过共享代表行累加。
- compact 完成全部批准后才取得写入容器。删除 buffer 前，无论原生列表
  还是 `_History` 都先取得独立列表，避免 live 裁剪改变冻结前缀的下标。
- detach_undo 深拷贝一份局部记录再使用，保护 program、VM state/inputs/refs、
  rule、learning paths/values、普通 memory 值和 experience fields；同一 undo
  可重复用于父子/兄弟副本，其记录本身不被后续写入污染。

这不是透明的任意嵌套 CoW 字典。历史行、程序 code/expr、未变计数行按只读
约定共享；调用方不得持有旧行或内部容器后自行改写。`dict(model)` 也不能替代
fork helper。根级可变字段应整体替换；需要任意嵌套改写时先取得该局部值所有权。

## copy_memory 与成本

| 操作 | 行为和成本 |
| --- | --- |
| `_clone_for_eval(copy_memory=False)` | 独立 memory/experience 根；普通 memory 嵌套值只读共享。用于正常探针。 |
| `_clone_for_eval(copy_memory=True)` | experience 仍轻量 fork；仅普通 memory 一次深拷贝。用于选中的写入 shadow，随后跨 tick 复用。 |
| `freeze_model(model)` / `fork_model(model)` | 扫描 mode/submodel 元数据，O(mode/submodel 数)，不扫描 buffer、count rows 或程序人口。 |
| `fork_model(snapshot)` | 只复制经验根字段。 |
| fork 上 append | 共享历史前缀；最多复制 64 个新行引用，随后开启下一个块；O(1) 对历史长度。 |
| live 原生 buffer append | 继续原生 list append，无额外历史扫描。 |
| 显式历史裁剪 | 已有选择过程扫描历史；批准后物化一个独立列表，O(历史长度)。 |
| `copy.deepcopy(model)` / `core.state_dict()` | 显式导出会将 `_History` 物化成普通 list，O(历史长度)；不要用于逐 tick 快照。 |

普通观察原有的当前计数表/视图/程序人口处理成本未消失；本修复不声称整个 tick
O(1)。没有缓存全生命深拷贝，也没有套用会在访问子容器时改变父归属的旧 CoW。
若普通 memory 本身存有巨型历史，`copy_memory=True` 仍会复制它，应由集成方
控制为选中 shadow 的一次创建。helper 按单线程 core 合同工作。

直接 `json.dumps` 带 `_History` 的内部 fork 不在接口合同内；先走已有
`state_dict()`/显式 deepcopy 得到 JSON 普通数据。测试只在内存 roundtrip，未正式保存。

## 验证

`seed/tests/test_c17_isolation.py` 调用真实 `_clone_for_eval` 和 `_apply_undo`，
没有模拟这两处接线。范围含两级/兄弟 fork、live 与副本未来独立观察、重复 undo、
保留观察后撤字段、merge/aliases、六类 compact、原生 live 裁剪、经验程序及数值
alphabet、空前缀/多块遍历/导出。十万条旧 buffer 的哨兵禁止遍历、切片和 deepcopy，
并禁止普通 fork 使用 deepcopy。

最终定向命令（只运行本文件）：

```powershell
python -X utf8 -m pytest seed/tests/test_c17_isolation.py -q
```

最终实测：**24 passed in 0.41s**；本次文件的 `git diff --check` 无输出。

这里的 24 项只检验快照。完整 C17 的联合检查、代码版本与独立生活结果见
[C17 回执](../evidence/c17/RESULTS.md)，不把两个测试计数相加。
