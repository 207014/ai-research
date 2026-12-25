---
id: exp-ext-t58-self-injury
title: T58 自伤事故——用 PowerShell 文本重写改含非 ASCII 的源码，一次往返打烂 915 处
type: experience
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 为了把一个函数名改回旧名，用 `(Get-Content -Raw) ... | Set-Content` 改 growth.py，宿主按 ANSI(cp936) 解码再编码，造成 915 处损坏、337 行非法 UTF-8；靠损坏前遗留的 `__pycache__` 字节码常量逐字恢复。教训：批量替换一律用 Python 显式 utf-8 或 edit 工具，改完立刻 compileall。
tags: [编码, 事故, Windows, 恢复, 机械护栏]
source_paths:
  - C:/AI/小梦2/docs/architecture/T58-一次自伤事故与恢复记录-20260909.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 1
  notes: "读全文 T58（94 行）；与之配套的机械护栏见 T65 教训 A"
deletion_readiness: ready
what_would_be_lost: "若删掉 C:/AI/小梦2，会失去：(1) 事故的原始字节证据（132344 vs 133271、915 处损坏点、337 行非法 UTF-8 的清单）；(2) 122 个遗留 U+FFFD 的精确行号；(3) 修复脚本路径。本卡已完整承接机制、规模、恢复四步与三条纪律，且 T58 原文已逐字抢救到 code/ext-xiaomeng2/docs/。"
salvaged_code:
  - code/ext-xiaomeng2/docs/T58-一次自伤事故与恢复记录-20260909.md
relations:
  - type: led_to
    target: exp-ext-t65-guardrails
    evidence: "C:/AI/小梦2/docs/architecture/T65-教训清单与机械护栏-20260909.md:14 「详见 T58」——T65 的教训 A 就是这次事故，并由此配上了机械护栏"
  - type: derived_from
    target: proj-ext-xiaomeng2
    evidence: "C:/AI/小梦2/docs/architecture/T58-一次自伤事故与恢复记录-20260909.md:1-2 事故对象是该仓的 src/xiaomeng/neural/growth.py"
---

## 发生了什么

2026-09-09，在一个**没有 git** 的仓库里，为了把 `growth.py` 里的一处函数名从 `_observation_nodes()` 改回已有的 `_input_nodes()`，图省事用了 PowerShell 单行文本重写：

```powershell
(Get-Content src\xiaomeng\neural\growth.py -Raw) -replace '_observation_nodes\(\)', '_input_nodes()' |
    Set-Content src\xiaomeng\neural\growth.py -NoNewline
```

这条路径**按系统 ANSI(cp936) 解码再编码**，而文件里有大量非 ASCII（中文注释与 docstring）。产生两类破坏（`T58:20-24`）：

1. **吞字节**：多字节 UTF-8 字符的第 3 个字节被替换成字面 `?`（0x3F）⇒ 文件不再是合法 UTF-8（`UnicodeDecodeError: invalid continuation byte`），解码后表现为 `U+FFFD` + `?`。
2. **整字替换**：在 cp936 里不存在的字符（`≥`/`⇒`/`Σ`/`⚠`）整字变成一个 `?` —— **这是合法 UTF-8，只做字节扫描根本发现不了**。

**规模**（`T58:26-27`）：132344 字节（原 133271）、**915 个损坏点**、337 行含非法 UTF-8；每次循环里换行也被吃掉，于是注释行会把后面的注释/代码一起吞掉。

**它当时立刻被发现了**：同一个命令里的 `compileall` 直接报错，没有进入任何真实运行 —— 事故窗口内没有跑过生产、没有写数据根、没有提交图变异（`T58:29-30`）。

## 根因（不是表象）

不是"命令写错了"，而是**把文件内容交给了一个编码不确定的宿主 cmdlet 做往返**：`Get-Content`/`Set-Content` 的默认编码随宿主与版本而变，一次往返就能毁掉一个文件；而当时图的是"一行搞定"。**"看起来等价的一行替换"与"字节级无损"是两件事。**

## 代价

- 915 处损坏、337 行非法 UTF-8、一个合法 UTF-8 但语义已被替换的隐藏损坏面。
- 事故窗口内**没有**任何运行被污染（唯一幸运点），但恢复需要四步人工重建。
- 遗留 **122 个 `U+FFFD`** 分布在 76 行注释里，至今需要人工按上下文补字（当时那个字已不可知）。

## 下次怎么做（可直接抄）

1. **绝不用 PowerShell 文本重写去改含非 ASCII 的源码**。批量替换一律用 Python（显式 `encoding="utf-8"`）或 `edit`/`write` 工具；**不用 shell 的 here-string / 引号拼接**（T65:22-24 记录：这条规则之后仍被犯过一次——用 `python -c @'...'@` 传含引号的中文，PowerShell 把引号吃掉导致 SyntaxError，当场改用脚本文件）。
2. **改文件前先确认存在可用的校对源**。本项目没有 git，唯一事故兜底是 `__pycache__/growth.cpython-310.pyc`：它的文件头记着源文件大小 **133271**（损坏后 132344），`co_consts` 里有**全部字符串常量**（含每个 docstring 原文）。**别清 `__pycache__`**。
3. **恢复方式必须是"等长 + 逐字校验"**，任何会插入/删除的方式一律否决。四步（`T58:40-57`）：
   - **常量驱动替换**：取每个常量中段 12 字符短种子定位，多种子必须指向同一起点；按"字符数不变"推跨度；用 `difflib` 操作码校验"所有非 equal 段在文件侧只由 `U+FFFD`/`?` 组成"；**通过才替换，且等长替换**。
   - **收尾引号修复**：`。"""` 被吃成 `。?""` 的改回三引号。
   - **拆开粘连行**：注释吞掉下一行时，在 `U+FFFD?` 之后按缩进重新拆行。
   - **常量区整段重建**：`GROWTH_SCHEMA_TAG` … `OPERATING_POINT` 被粘进注释导致 `NameError`；其字面值由字节码常量独立核对（`"dn-error-driven-growth-v1"` / `2` / `6` / `64` / `4` / `8` / `0.8` / `16` / `512` / `4` / `8` / `8` / `1` / `1` / `0.5`），按行号区间整段替换，替换前后都打印复核。
   - **走过的弯路**（同记，避免重复）：先试"按引号切字符串区域"不行（损坏把收尾 `"""` 也吃掉，边界不可靠）；再试"双向局部对齐"不行（**它会自己插入/删除字符**，实测把 docstring 行数改了、把 `不占"接受额度"` 改成 `不占额接受额度"`）⇒ 已废弃、草稿丢弃；最后用等长替换才收敛。
4. **事故一旦发生**：立刻停止写入，先固定证据（损坏副本、字节码摘要、行号清单），再恢复。

## 当时的现场证据（验收，全部可复跑）

| 检查 | 结果 |
|---|---|
| `ast.parse` | 通过（2482 行） |
| `python -m compileall -q src` | 通过 |
| `import xiaomeng.neural.growth` | 通过 |
| 受损字符落在字符串/文档字符串内的数量 | **0** |
| 受损字符落在注释内的数量 | 122（76 行）—— 仅注释，不影响行为 |
| `tests/unit/neural` + DN 契约测试 | **336 passed**（修复后首轮即通过） |
| 全量测试 | **993 passed / 0 failed** |
| `.probe_drift.py` | violations: 0 |

**诚实措辞**（`T58:74-77`）：代码、全部字符串字面量、全部 docstring 已精确恢复（由损坏前字节码常量逐字校验），行为由全量测试与漂移审计背书；**只有 122 个注释字符仍是占位** —— 当时被吞掉的那个字已不可知，**没有猜：猜会在注释里留下看起来合理但错误的说明，比留一个可见的占位更危险**。

**没有做的事**（同样要保留）：没有为了让测试通过而放宽任何断言；没有改任何数据根；没有把损坏副本留在 `src/` 里（它会让源码扫描类测试无法解码 —— 实测 `test_no_hidden_continuation_switch_exists_in_the_production_interface` 因此失败，移出 `src/` 后 12/12 通过）。