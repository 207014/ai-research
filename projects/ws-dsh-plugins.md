---
id: proj-ws-dsh-plugins
title: DSH 本地插件系：四个 @local 包（闸门/上下文面板/系统提示词/团队房间）
type: project
status: paused
created: 2026-11-01
updated: 2026-11-01
summary: 为 DSH 本体写的四个本地插件包（@local/dsh-theory-gate-3、session-context-panel-3、dsh-system-prompt-file、dsh-team-room）：都走 package.json 声明 dsh.bundle.patch → cordis.patch.yml、client 侧 inject 对话 UI、locale 放 en/zh 的同一装配形态。闸门与房间的方法已成知识卡，四包源码逐字保留。
tags: [dsh, 插件, cordis, 多智能体, 权限]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/theory-gate-3
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/session-context-panel-3
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/system-prompt-file
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/dsh-team-room
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/composer-pause-resume-2
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/verify
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 12
  notes: "读了四个包的 package.json 全文；theory-gate-3/index.js 读前 90/421 行；dsh-team-room/index.js 读前 70/943 行；session-context-panel-3 与 system-prompt-file 只读 package.json 未读 index.js；composer-pause-resume-2 与 verify/、acceptance/ 只做文件清单扫描"
deletion_readiness: partial
what_would_be_lost: "①`composer-pause-resume-2/`（6 文件：.js×2 + .json×2 + .svg + .yml）与 `composer-pause-resume-2.test.mjs`(4 KB) 未被逐字保留；②`verify/` 30 文件（773 KB，含 src-ui-conversation-client.js 773 KB、api-catalog.js 663 KB 等 DSH bundle 转储）、`acceptance/` 11 文件（PTC yml dump + 脚本）未保留——它们是「怎么验证 DSH 内部行为」的方法载体；③四个包的源码已逐字保留，丢的只是上面两处验证工具与 composer 补丁。"
references:
  - "theory-gate-3/index.js:29-33（四级 TIERS 表）"
  - "theory-gate-3/index.js:54-65（WRITE_TOKENS 黑名单与 READ_ONLY_COMMAND 白名单）"
  - "dsh-team-room/index.js:30-39,44-59（限流 DEFAULTS 与按服务端口径量字节）"
  - "session-context-panel-3/package.json:2-3,20-31（新包身份 + dsh.client.inject 形态）"
  - "DSH-取长补短-交付说明-20261022.md:5（没有重打包 app.asar，而是用 DSH 官方插件 API 实现同等效果）"
salvaged_code:
  - code/ws-theory-gate/index.js
  - code/ws-theory-gate/package.json
  - code/ws-theory-gate/cordis.patch.yml
  - code/ws-theory-gate/locale/zh.json
  - code/ws-session-context-panel/index.js
  - code/ws-session-context-panel/package.json
  - code/ws-session-context-panel/locale/zh.json
  - code/ws-system-prompt-file/index.js
  - code/ws-system-prompt-file/package.json
  - code/ws-dsh-team-room/index.js
  - code/ws-dsh-team-room/package.json
  - code/ws-dsh-team-room/locale/zh.json
relations:
  - type: led_to
    target: know-ws-theory-gate-tiering
    evidence: "theory-gate-3/index.js:29-33 的 TIERS 表与 :54-65 的写令牌黑名单是分级判定的完整实现"
  - type: led_to
    target: know-ws-agent-room-fanout-budget
    evidence: "dsh-team-room/index.js:30-39 DEFAULTS 限流表与 :44-59 字节预算口径"
  - type: caused_by
    target: exp-ws-plugin-needs-restart-not-hot-reload
    evidence: "session-context-panel / -2 / -3 三个并列包（各 7 文件）证明改版是以新包身份发布的"
  - type: reused_in
    target: ach-ws-dsh-upgrades-acceptance
    evidence: "acceptance/验收结果-20261022.md:10 G 项（winmcp 工具）与 :13 E 项（四个技能）是这批插件的验收读数"
---

## 是什么

四个为 DSH 本体写的本地插件（都带 `@local/` 前缀、`private: true`、纯 ESM）：

| 包 | 目录 | version | 作用（package.json description 原文要点） |
|---|---|---|---|
| `@local/dsh-theory-gate-3` | `theory-gate-3` | 3.0.0 | 自适应理论闸门，按会话隔离理论文件；只读免理论、文档要轻量、代码要标准、变大升深度 |
| `@local/session-context-panel-3` | `session-context-panel-3` | 1.3.0 | 会话级固定上下文面板，开关打开时每条消息都前置该上下文 |
| `@local/dsh-system-prompt-file` | `system-prompt-file` | 1.0.0 | 把 `$DSH_HOME/system-prompt.md` 内容作为必需 system-prompt 段注入，每次装配重读 |
| `@local/dsh-team-room` | `dsh-team-room` | 0.2.0 | 队友共享房间：一条发言落房间流并投递给除发送者外的全体成员，去掉 Lead 中转 |

另有 `composer-pause-resume-2/`（6 文件）与同名 `.test.mjs`(4 KB)：输入框暂停/恢复功能的补丁与测试。


## ★ 原理（为什么这么做 / 机制是什么）

**为什么能力做在插件层**：改安装包（app.asar）不可回滚且随升级丢失；官方插件 API 可以在不改包的前提下拦截 `system-prompt/assemble`、注入对话 UI 区、注册命令。
**为什么改版要换包身份**：插件在启动装配期解析一次，运行期不重载（`exp-ws-plugin-needs-restart-not-hot-reload`）⇒ 三个并列的 `session-context-panel*` 目录就是「用新包名发布新版」的产物。

## ★ 怎么实现（方法、命令、参数、阈值）

包形态（四包一致）：`package.json` 里 `dsh.bundle.patch` 指向 `cordis.patch.yml`；client 侧 `dsh.client = {platform:web, immediately:true, inject:[@deepseek-ai/dsh-client-ui-conversation]}`；`exports` 放 `.`/`./client`/`./locale/*.json`/`./icon`。
判据：改了 JS 后必须重启或换包身份才生效；client 侧改动还要 `pnpm run dev:web` 在跑，否则重建 Web 产物并刷新页面。

## ★ 参考了什么（对应 frontmatter 的 `references`）

- theory-gate-3/index.js:29-33（四级 TIERS 表）
- theory-gate-3/index.js:54-65（WRITE_TOKENS 黑名单与 READ_ONLY_COMMAND 白名单）
- dsh-team-room/index.js:30-39,44-59（限流 DEFAULTS 与按服务端口径量字节）
- session-context-panel-3/package.json:2-3,20-31（新包身份 + dsh.client.inject 形态）
- DSH-取长补短-交付说明-20261022.md:5（没有重打包 app.asar，而是用 DSH 官方插件 API 实现同等效果）

## ★ 完成了什么（状态 + 可复算读数）

paused。四个包的 `index.js` + `package.json` + `cordis.patch.yml` + `icon.svg` + `locale/{en,zh}.json` 逐字保留在 `code/ws-{theory-gate,session-context-panel,system-prompt-file,dsh-team-room}/`。
**未读**：`session-context-panel-3/index.js`(13.7 KB) 与 `system-prompt-file/index.js`(1.3 KB) 正文；`dsh-team-room/index.js` 只读前 70/943 行。

## 到哪一步（事实层）

- 装配形态（四个包一致，以 `dsh-team-room/package.json:14-21` 为例）：
  ```json
  "dsh": {
    "bundle": { "patch": "./cordis.patch.yml" },
    "client": { "platform": "web", "immediately": true, "inject": ["@deepseek-ai/dsh-client-ui-conversation"] }
  }
  ```
  无 client 侧的两个包（theory-gate、system-prompt-file）只声明 `dsh.bundle.patch`。
- `exports` 统一放出 `"."`、`"./client"`、`"./locale/*.json"`、`"./icon"`。
- 体积（实测）：`dsh-team-room/index.js` 38.8 KB 最大，`theory-gate-3/index.js` 16.9 KB，`session-context-panel-3` index.js 13.7 KB + client.js 12.9 KB，`system-prompt-file/index.js` 1.3 KB（最小）。
- 目录 mtime：`session-context-panel` 系三个包在 2026-10-30 18:41/18:43/18:44 三分钟内连续落盘；`theory-gate-3` 2026-10-31 12:59；`system-prompt-file` 2026-10-31 13:26；`dsh-team-room` 2026-11-01。
- 配套验证目录：`verify/`(30 文件 / 1.91 MB，含 DSH bundle 的 src-*.js 转储与 asar/domdump 脚本)、`acceptance/`(11 文件，PTC 相关 yml + 解析脚本)。

## 结论与留下的资产（语义层）

- 这批插件的共同设计取向：**能力加在插件层而不是改安装包**——`DSH-取长补短-交付说明` 明确写「H/J 没有重打包 `app.asar`，而是用 DSH 官方插件 API 实现同等效果，已用真实 headless 会话验证」（该文件 `:5`）。
- 四个包的方法内容已分别成卡：闸门分级（`know-ws-theory-gate-tiering`）、房间限流与字节预算（`know-ws-agent-room-fanout-budget`）、会话固定上下文（本卡只记装配形态，实现未读）。
- **未读的部分**：`session-context-panel-3/index.js`(13.7 KB) 与 `system-prompt-file/index.js`(1.3 KB) 的具体实现；`composer-pause-resume-2` 的补丁内容。

**留下的资产**：四个包的 `index.js` + `package.json` + `cordis.patch.yml` + `icon.svg` + `locale/{en,zh}.json`，逐字存于 `D:\知识库\code\ws-{theory-gate,session-context-panel,system-prompt-file,dsh-team-room}\`。

## 坑与教训

- **改 JS 不热加载**：见 `exp-ws-plugin-needs-restart-not-hot-reload`；改版只能重启或换新包身份，三个并列 `session-context-panel*` 目录就是证据。
- **client 侧改动有额外门槛**：只有 `pnpm run dev:web` 在跑时才会自动重建并热更；否则必须重建 Web 产物 + 刷新页面。
- 插件依赖宿主注入点（如 team-room 声明 `inject = ['agentTeams','tools','commands','webServer','agents','systemPrompt']`），宿主升级会直接打穿插件。

## 待办 / 可清理项

`cleanup_candidate: false`。若用户要删，建议先补两件事：把 `composer-pause-resume-2/`、`verify/`、`acceptance/` 三处逐字保留（合计约 2 MB，成本低），以及补读 `session-context-panel-3/index.js` 的上下文注入实现。