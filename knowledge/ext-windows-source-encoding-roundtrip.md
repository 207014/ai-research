---
id: know-ext-windows-source-encoding-roundtrip
title: Windows 上改含有非 ASCII 的源码/数据文件——三条会静默毁文件的路径与对策
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 本机实测的三类字节级损坏：①PowerShell 文本往返按 cp936 编码，一次造成 915 处损坏（含字节扫描查不出的合法 UTF-8 整字替换）；②write_text 把换行翻成 CRLF，清单哈希每行差 1 字节（实测 480002）；③python -c 传中文被 shell 吃掉引号。对策：显式 utf-8、write_bytes、改完立刻 compileall。
tags: [编码, UTF-8, Windows, 字节保真, 语料清单, 坑]
source_paths:
  - C:/AI/小梦2/docs/architecture/T58-一次自伤事故与恢复记录-20260909.md
  - C:/AI/小梦2/docs/00-唯一入口-项目现状与路线总表.md
  - C:/AI/小梦2/docs/architecture/T65-教训清单与机械护栏-20260909.md
confidence: high
unread: false
extraction:
  read_level: full
  files_read: 3
  notes: "读全文 T58(94行)、T65(110行)、00-唯一入口(287行)；三条路径都有实测数字与现场"
deletion_readiness: ready
what_would_be_lost: "若删掉 C:/AI/小梦2，会失去三条损坏的原始现场（132344 vs 133271、915 处点清单、480002 字节差、SegmentManifestError 报错文本）。本卡已承接全部机制与对策，三份原文亦已逐字抢救。"
salvaged_code:
  - code/ext-xiaomeng2/docs/T58-一次自伤事故与恢复记录-20260909.md
  - code/ext-xiaomeng2/docs/T65-教训清单与机械护栏-20260909.md
  - code/ext-xiaomeng2/check_holdout_seen_from_events.py
relations:
  - type: derived_from
    target: exp-ext-t58-self-injury
    evidence: "C:/AI/小梦2/docs/architecture/T58-一次自伤事故与恢复记录-20260909.md:13-27（路径①②的实测）与 C:/AI/小梦2/docs/00-唯一入口-项目现状与路线总表.md:268-270（换行翻译坑与 write_bytes 规则）"
---

## 结论

**在本机（Windows 11 + PowerShell）上，改含有非 ASCII 的源码/数据文件有三条会"静默毁数据"的路径，全部有实测现场：**

**① 宿主文本 cmdlet 的编码往返。** `(Get-Content -Raw) -replace ... | Set-Content -NoNewline` **按系统 ANSI(cp936) 解码再编码**：

- **吞字节**：多字节 UTF-8 字符的第 3 字节被换成字面 `?`(0x3F) ⇒ 文件不再合法 UTF-8（`UnicodeDecodeError: invalid continuation byte`）。
- **整字替换**：cp936 里不存在的字符（`≥`/`⇒`/`Σ`/`⚠`）整字变成一个 `?` —— **这是合法 UTF-8，只做字节扫描根本发现不了**。
- 实测后果：133,271 → 132,344 字节、**915 个损坏点、337 行非法 UTF-8**，且换行被吃掉会让注释吞掉后面的代码（`T58:20-27`）。

**② `write_text` 的换行翻译。** Windows 上写语料/清单用 `write_text`，`\n` 会被翻成 `\r\n` ⇒ 清单哈希与盘上文件**每行差 1 字节**；本项目实测差 **480002** 字节，运行时报 `SegmentManifestError`（`00-唯一入口-项目现状与路线总表.md:268-270`）。

**③ shell 引号吞噬。** 用 `python -c @'...'@` 传含引号的中文，PowerShell 把引号吃掉 ⇒ `SyntaxError`；当场改用脚本文件（`T65:22-24`）。

## 成立条件与边界

**对策（可直接抄的硬规则）**：

1. 批量文本替换**一律用 Python（显式 `encoding="utf-8"`）或 `edit`/`write` 工具**；不用 shell 的 here-string / 引号拼接（`T65:21-24`）。
2. **写语料/二进制一律 `write_bytes`，不用 `write_text`**；这条已被项目逐字记进技能 `eol-and-byte-discipline`（`00-唯一入口...md:268-270`）。
3. **每次改动后立刻 `python -m compileall -q src`** —— 非法 UTF-8 会当场报错；T58 事故就是被这一条在**几秒内**发现的（`T65:19-20`）。
4. **段落清单必须从码位 0 起平铺整条流**，题头算在第 0 段里面（`00-唯一入口...md:271`）。
5. 文件编码 **UTF-8 无 BOM、行尾 `\n`**（`D:/知识库/SCHEMA.md:219`，与本机纪律一致）。

**边界**：

- 这套对策保护的是"字节保真"，**不保护语义正确性** —— ②类损坏在只做字节扫描时**完全不可见**，必须用"逐字校验"（等长替换 + `difflib` 操作码检查）而不是"编码是否合法"。
- **无 git 的小项目**：唯一兜底是 `__pycache__` 字节码（`co_consts` 含全部 docstring/字符串常量，文件头记源文件大小），它**不覆盖注释**；所以恢复后注释里仍可能有 122 个 `U+FFFD` 无法补回（`T58:86-88, :74-77`）。

## 证据

- 路径①现场：`C:/AI/小梦2/docs/architecture/T58-一次自伤事故与恢复记录-20260909.md:13-27`（命令原文、两类破坏、规模数字）。
- 路径②现场：`C:/AI/小梦2/docs/00-唯一入口-项目现状与路线总表.md:268-270`（差 480002 字节与 `SegmentManifestError`）。
- 路径③现场：`C:/AI/小梦2/docs/architecture/T65-教训清单与机械护栏-20260909.md:22-24`。
- 恢复方法的边界：`T58:40-57`（等长替换四步 + 被否决的"双向局部对齐"因为它会自己插入/删除字符）。
- 恢复后的验收读数：`ast.parse` 通过（2482 行）、`compileall` 通过、字符串/docstring 内受损字符 **0**、注释内 122（76 行）、全量测试 **993 passed / 0 failed**（`T58:63-72`）。

## 反例 / 已被证伪的相关说法

- **"用 `-replace` 做一行文本替换是等价的"** —— 实测否：一次往返 915 处损坏（路径①）。
- **"文件能正常打开/能编译就没事"** —— 实测否：整字替换后的文件是**合法 UTF-8**，字节扫描和普通读取都发现不了（`T58:23-24`）。
- **"用能插入/删除的对齐算法修复更快"** —— 实测否：它会改行数、改内容（把 `不占"接受额度"` 改成 `不占额接受额度"`）⇒ 必须用"等长 + 逐字校验"（`T58:54-57`）。