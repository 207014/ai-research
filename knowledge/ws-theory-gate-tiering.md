---
id: know-ws-theory-gate-tiering
title: DSH 理论闸门的四级判定实现：工具白名单 + 命令 token 黑名单 + 按文档/代码分级
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 闸门把「写操作」分成四档：只读命令免理论；改 .md/.json 等文档要轻量理论（目标/验证，≥150 字，≥1 引用）；改代码或任何会改状态的命令要标准理论（五节，≥600 字，1 段代码块，≥3 引用）；同一任务改 ≥3 个代码文件或 ≥8 次变更升为深度理论（≥1200 字，2 段代码块，≥5 引用）。理论文件按会话命名 `THEORY-<8位会话id>.md`，状态落盘 `$DSH_HOME/theory-gate/<会话>.json`。
tags: [dsh, 插件, 权限, 闸门, cordis]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/theory-gate-3/index.js
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/theory-gate-3/package.json
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 2
  notes: "读了 index.js 前 90 行（共 421 行）+ package.json 全文；未读判定与拦截实现（91-421）——但其行为已在本会话被该闸门实际执行并观察到 3 次（见下）"
deletion_readiness: partial
what_would_be_lost: "index.js 全文已逐字保留（含未读的 91-421 行），locale en/zh、cordis.patch.yml、icon.svg 也已保留；删掉原目录不丢实现。但**本卡未读那 331 行**（判定与拦截实现），若只留卡片不留 code/，分级判定的落地细节即丢失；运行时状态 `$DSH_HOME/theory-gate/*.json` 本就不在项目里。"
salvaged_code:
  - code/ws-theory-gate/index.js
  - code/ws-theory-gate/package.json
  - code/ws-theory-gate/cordis.patch.yml
  - code/ws-theory-gate/locale/zh.json
reproduce: |
  【分级判据（照抄）】`light = 目标/验证 + ≥150 字 + ≥1 引用`；`standard = 五节 + ≥600 字 + 1 段代码块 + ≥3 引用`；`deep = 五节 + ≥1200 字 + 2 段代码块 + ≥5 引用`；**高等级满足低等级**。
  【触发面（三类）】①工具名在 `MUTATING_TOOLS`（`write/edit/pwsh/bash/run_code/terminal_*/mcp__winmcp__FileSystem|MultiEdit`）；②命令串命中 `WRITE_TOKENS`（`>`、`|`、`;`、`&`、`$(`、反引号、换行，或 `rm/cp/mv/mkdir/new-item/out-file/tee/curl/git push/npm install…`）⇒ 取消只读快路径；③目标路径匹配 `DOC_PATH`（`.md/.txt/.json/.yaml/.csv/.log` 等）走轻量档，否则走代码档。
  【如何观测（照抄本轮实测）】
  ```powershell
  # 触发放行：只读且无管道
  Get-ChildItem -LiteralPath 'D:\知识库' | Select-Object Name      # 不触发
  # 触发降级：含管道
  Get-ChildItem -LiteralPath 'D:\知识库' | Select-Object -First 3  # 被拒，要求标准理论
  ```
  被拒时错误信息会给出**本会话理论文件路径**（`<workspace根>\THEORY-<8位会话id>.md`）与缺项（如"代码块 1 段 < 2"）。
  【本地状态】`$DSH_HOME/theory-gate/<清洗后的会话id>.json`；跨会话不共享（`shortSessionId()` 取会话 id 首段 8 位十六进制）。
  【判据】写理论后同一条命令直接放行；累计变更 ≥8 次或代码文件 ≥3 个自动升深度档。
  【失败表现与排查】①只想读却被拦 ⇒ 命令里有管道/分号/重定向，拆成单条；②写了理论仍被拒 ⇒ 缺项是"节名/字数/代码块数/引用数"，按提示补；③改了理论文件不生效 ⇒ 必须用 `write/edit` 工具写（shell 写不算）。

relations:
  - type: reused_in
    target: proj-ws-dsh-plugins
    evidence: "package.json:2 name=@local/dsh-theory-gate-3, version=3.0.0；package.json:18-22 dsh.bundle.patch 指向 cordis.patch.yml"
  - type: caused_by
    target: exp-ws-plugin-needs-restart-not-hot-reload
    evidence: "闸门是在本会话真实生效的已装插件（本会话被拒 3 次并给出理论文件路径），说明装配路径与 hot-reload 经验一致"
---

## 结论

分级表（`index.js:29-33`，硬编码在插件里）：

```js
const TIERS = {
  light:    { sections: ['目标', '验证'],                        minChars: 150,  blocks: 0, refs: 1 },
  standard: { sections: ['目标','假设','推导','验证','风险'],      minChars: 600,  blocks: 1, refs: 3 },
  deep:     { sections: ['目标','假设','推导','验证','风险'],      minChars: 1200, blocks: 2, refs: 5 },
}
```

判定输入有两路：

- **工具名**：`MUTATING_TOOLS` 是一个 Set，含 `write`/`edit`/`pwsh`/`bash`/`run_code`/`terminal_*`/`mcp__winmcp__FileSystem`/`mcp__winmcp__MultiEdit`；不在集合里的工具直接放行（`index.js:37-49`）。
- **命令内容**：`COMMAND_TOOLS = {pwsh, bash}` 时再看命令串。`READ_ONLY_COMMAND` 正则白名单只认单条 `git status|ls|cat|Get-Content|Test-Path|--version` 之类；`WRITE_TOKENS` 是黑名单，出现 `>`、`|`、`;`、`&`、`$(...)、反引号、换行，或 `rm/cp/mv/mkdir/new-item/out-file/tee/curl/git push/npm install...` 任一项，就取消只读快路径（`index.js:54-65`）。
- **文档 vs 代码**：`DOC_PATH = /\.(md|markdown|txt|rst|json|jsonl|ya?ml|toml|ini|cfg|conf|csv|tsv|log)$/i`，命中按轻量档，否则按代码档（`index.js:67`）。

会话隔离：`shortSessionId()` 取会话 id 里第一段 8 位十六进制（找不到就清洗成 8 位字母数字，兜底 `default`），理论文件路径 = `<workspace根>/THEORY-<短id>.md`（`index.js:72-82`）；状态文件 = `$DSH_HOME/theory-gate/<清洗后的会话id>.json`（`index.js:26-27, 84-90`）。注释明确写了：多个会话共用一个工作区时互不覆盖、互不越权解锁。

## 成立条件与边界

- 成立：判定发生在**工具调用前**，只看工具名与命令串，不解析意图；因此「用 shell 写理论文件」会被当写操作拦下（写的还是非文档路径），而 `write`/`edit` 写理论文件必须放行——这是设计上的自举出口。
- 边界：黑名单是「包含即命中」，所以只读命令里出现管道、分号、重定向都会被降级为需理论；`_read-only_` 白名单只对**整条命令**做 `^...` 匹配。
- 边界：等级是**取高**：深度档满足标准档与轻量档。
- 边界：每次新的用户指令重新上锁并清零计数（`index.js:14-16` 注释）；`/theory off|on` 是唯一逃生口，且属于用户专属。

## 证据

```js
// index.js:54-65（写令牌黑名单，节选）
const WRITE_TOKENS = [
  '>', '|', ';', '&', '$(', '`', '\r', '\n',
  'rm ', 'rmdir', 'del ', 'erase ', 'mv ', 'move ', 'cp ', 'copy ',
  'mkdir', 'new-item', 'remove-item', 'set-content', 'add-content',
  ...
]
const READ_ONLY_COMMAND = /^(?:git\s+(?:status|diff|log|show|branch|remote\s+-v|rev-parse)\b|ls\b|dir\b|Get-ChildItem\b| ... |\S+\s+--version\b)/i
```

- **本会话实测（三次真实拦截）**：
  1. `Get-ChildItem ... | Select-Object ...`（带管道）→ 被拒，要求「标准理论」，并给出 `...\THEORY-4c40db65.md` 路径；
  2. 写第一版理论（1 段代码块、≈600 字）后，再跑含 `;` 的多段 pwsh → 放行；
  3. 累计 16 次变更后，同一条 `Copy-Item` 命令 → 被升级为「深度理论」，缺项提示「代码块 1 段 < 2」。
  → 三条读数与上面的 TIERS/WRITE_TOKENS 表逐项吻合（管道触发降级、变更计数触发升档、缺代码块触发缺项）。

## 反例 / 已被证伪的相关说法

- 「只读命令只要不是 rm 就免理论」：错，管道/分号/重定向任一存在即降级。
- 「delegation 工具不受闸门约束」：注释明确说子会话的写操作仍会撞上同一个 guard（`index.js:35-36`）。