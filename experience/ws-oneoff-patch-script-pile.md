---
id: exp-ws-oneoff-patch-script-pile
title: 经验：根目录 160 个一次性脚本，其中 80 个是补丁——返工的形状
type: experience
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 工作区根实测有 160 个 `_*.py`（382 KB，2026-10-20 ~ 10-27），其中 `_patch|_fix|_clean|_remove|_restore|_revert` 前缀 80 个；同一目标的补丁反复迭代成串（`_fix_region_giant_make{,2,3}`、`_patch_city{,2,3,4,5}`、`_fix_npc_insert1..7`），说明当时是「跑→看→再补一行」的循环，而不是先定清口径。
tags: [返工, 生成脚本, 补丁, 工程纪律, 现场证据]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 3
  notes: "用只读命令实测了 160/80 的计数与文件清单；逐字读了其中 3 个代表（_patch_door_keys.py、_fix_door_spawns.py、_remove_batch_maps.py），其余 157 个未读内容"
deletion_readiness: partial
what_would_be_lost: "160 个脚本已逐字保留其中 7 个；未读的 153 个里可能还有独立的解析口径（例如 _find_containers.py 的容器扫描、_inspect_textures.py 的贴图探测）——这些一旦删除就只剩文件名。"
relations:
  - type: led_to
    target: exp-ws-inplace-patch-single-source
    evidence: "80/160 的补丁占比与 _patch_door_keys.py 的就地改写模式一致：每次修正都新增一个补丁脚本而不是改口径"
---

## 发生了什么

实测读数（只读命令，可复核）：

```powershell
$root='C:\Users\<user>\Documents\deepseek-harness\default-workspace'
$oneoff=Get-ChildItem -LiteralPath $root -File -Filter '_*.py'
# → 160 个文件 / 382 KB，最早 2026-10-20，最晚 2026-10-27
($oneoff | Where-Object Name -match '^_(patch|fix|clean|remove|restore|revert)_').Count
# → 80
```

同名系列反复迭代的实例（文件名即可见）：

| 系列 | 个数 | 说明 |
|---|---|---|
| `_fix_npc_insert*.py` | 7（1→7） | 同一件事改了七次 |
| `_patch_city*.py` | 5（无序号→5） | 同一张地图补了五次 |
| `_fix_region_giant_make*.py` / `_fix_region_make*.py` | 3 + 2 | 生成器本体被反复修 |
| `_patch_center_alt*.py` / `_patch_town_names*.py` | 2 + 2 | 同上 |

## 根因（不是表象）

这是「**先跑生成器、看到问题、再补一条**」的循环在文件系统上的投影：由于生成脚本是唯一版本（见 `exp-ws-inplace-patch-single-source`），每次修正都只能新增一个补丁文件，而补丁**不可幂等、不可重放**，于是同一个问题常常需要 2–7 个补丁才能收敛（如 NPC 插入的 7 连补丁）。缺的不是技术，而是**先固定口径表再写码**的那一步。

## 代价

- 根目录 160 个脚本 / 382 KB，其中一半是补丁，阅读成本高（不知道先后顺序就无法判断当前状态）。
- 补丁链条不记录顺序：重跑生成器后，需要人工判断该重放哪几个补丁。
- 「哪一版是当前真相」只能靠 mtime 推断。

## 下次怎么做

1. **先写口径表再写码**：坐标口径、栅格对齐、命名规则、碰撞判据一旦写进文档（本库的 knowledge 卡就是在补这一课），就不需要 5 个 `_patch_city*`。
2. **补丁幂等 + 编号**：`if already_applied: return`，并在文件头写「前置：xxx；影响：yyy」。
3. **收敛成参数**：把补丁转成生成器的开关（`--door-keys`），而不是改源文本。
4. **一次性脚本用完归档**：`_query/`、`_w5a/` 这类探测目录是好的形态（探测脚本按主题归目录），值得推广。

## 当时的现场证据

- 实测：`_*.py` 160 个 / 382 KB；patch|fix|clean|remove|restore|revert 前缀 **80** 个
- `_fix_npc_insert.py` … `_fix_npc_insert7.py` 七个同系列文件并存（`Get-ChildItem` 列表可见）
- `_patch_city.py` … `_patch_city5.py` 五个并存
- 时间窗：2026-10-20 ~ 2026-10-27（八天）