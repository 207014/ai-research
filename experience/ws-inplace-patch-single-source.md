---
id: exp-ws-inplace-patch-single-source
title: 经验：补丁脚本就地改写生成脚本本身（不留 _v2、不留双份真相）
type: experience
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 工作区根的 `_patch_*`/`_fix_*` 系列不新建版本文件，而是用精确字符串匹配把修正直接写回生成脚本或产物：`_patch_door_keys.py` 读入 `_build_overworld.py`、替换两段 marker/remap 代码块、再 `write_text` 覆盖原文件。好处是永远只有一个生成器版本；代价是补丁与源脚本强耦合，源一旦改动，所有补丁立刻以 SystemExit 硬失败。
tags: [生成脚本, 补丁, 单一真相源, 返工, 工程纪律]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/_patch_door_keys.py
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/_build_overworld.py
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 2
  notes: "全文读完 _patch_door_keys.py(57 行) 与 _build_overworld.py(394 行)"
deletion_readiness: partial
what_would_be_lost: "补丁脚本已逐字保留；但「补丁链的顺序与历史」（哪些补丁先跑、跑过几次、被谁覆盖）没有记录在任何文件里，删掉根目录就只剩孤立脚本。"
---

## 发生了什么

修生成结果时，本项目不写 `_build_xxx_v2.py`，而是写一个**一次性补丁脚本去改源脚本**：

```python
# _patch_door_keys.py:3-4, 33-35, 56-57
p = Path(r"C:\Users\<user>\Documents\deepseek-harness\default-workspace\_build_overworld.py")
s = p.read_text(encoding="utf-8")
old = '''    sx, sy = spot or (cx, cy) ...'''
new = '''    sx, sy = spot or (cx, cy) ... 加上每门 marker ...'''
if old not in s:
    raise SystemExit("marker block missing")     # 匹配不到就硬失败，不静默
s = s.replace(old, new, 1)
...
p.write_text(s, encoding="utf-8")
print("patched door-specific return keys")
```

同一模式在 `_fix_door_spawns.py` 上表现为对**产物**就地改写（读 `*.tscn`、找缺失 Marker、把 `player_start` 的 position 复制一份追加到 `SpawnPoints` 末尾再写回，`:43-51`）。

## 根因（不是表象）

这是「**单一生成器**」纪律的副产品：项目禁止并存多个版本的生成脚本（否则无法判断哪个是真相）。于是唯一可行的修改路径就是就地改唯一的那份，改完立即生效。副作用是把「修改」表达成了**字符串匹配**——补丁的正确性完全依赖源脚本文本不变。

## 代价

- 补丁与源脚本**强耦合**：`_build_overworld.py` 一改，所有针对它的 `_patch_*` 立刻 `SystemExit("marker block missing")`。
- 补丁**不可重放**：同一条补丁跑两次会命中 `old` 匹配失败（因为 `old` 已被替换掉）——所以补丁**没有幂等性**，只能跑一次。
- 根目录因此堆积：实测根目录 `_*.py` 共 **160 个文件 / 382 KB**，其中 `_patch|_fix|_clean|_remove|_restore|_revert` 前缀的有 **80 个**（半数）。
- 修改历史只在文件名与 mtime 里，没有变更记录。

## 下次怎么做

1. 补丁脚本至少写成**幂等**的：先检测目标特征是否已存在（`if new_marker in s: return`），而不是靠 `old in s` 断言。
2. 给补丁加**顺序编号**或在文件头写「前置补丁/后置影响」，否则重跑生成器后不知道要补哪几个。
3. 更好的形态是把补丁收敛成生成器的参数（例如 `--door-keys`），而不是改源文本。本项目最终已有这个趋势（生成脚本里直接出现 `door_` 逻辑）。

## 当时的现场证据

- `_patch_door_keys.py:33-35` `if old not in s: raise SystemExit("marker block missing")`
- `_patch_door_keys.py:56` `p.write_text(s, encoding="utf-8")`（覆盖写唯一生成脚本）
- `_fix_door_spawns.py:49-53` 对产物追加 Marker 后 `target.write_text(...)`，并打印 `added_spawn_markers <n> unfixable <m>`
- 实测计数：根目录 `_*.py` 160 个 / 382 KB，其中 patch/fix 前缀 80 个（`Get-ChildItem -File -Filter '_*.py'`）