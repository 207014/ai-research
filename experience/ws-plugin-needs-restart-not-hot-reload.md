---
id: exp-ws-plugin-needs-restart-not-hot-reload
title: 环境经验：已安装的 DSH 插件改 JS 不热加载，必须重启或换新包身份
type: experience
status: active
created: 2026-11-01
updated: 2026-11-01
summary: 直接改已安装插件的 index.js 不会在运行中的 DSH 里生效；工作区里同一插件的三个并列包（session-context-panel / -2 / -3，package name 带 -2 / -3 后缀体现为独立包身份）就是这条约束留下的形状——改版要么重启 DSH，要么以新包名/新版本重新安装。客户端插件另有边界：只有 pnpm run dev:web 在跑时改动才会自动重建，其余一律要重建并刷新页面。
tags: [dsh, 插件, 热加载, 环境, cordis]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/session-context-panel
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/session-context-panel-2
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/session-context-panel-3
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/theory-gate-3/package.json
confidence: medium
unread: false
extraction:
  read_level: full
  files_read: 4
  notes: "读了三个 session-context-panel 目录的 package.json/文件清单与 theory-gate-3/package.json；插件自身的 index.js 未逐个读（那是各插件的方法内容，不属本条经验）"
deletion_readiness: partial
what_would_be_lost: "三个并列包目录是「改版靠新包身份」这一事实的唯一物证（同名不同后缀 + 各自 version）；若只删其中一个，链条就断了。"
salvaged_code:
  - code/ws-session-context-panel/package.json
  - code/ws-theory-gate/package.json
relations:
  - type: evidence_for
    target: proj-ws-dsh-plugins
    evidence: "session-context-panel / -2 / -3 三个目录各 7 文件（.js×2、.json×3、.svg×1、.yml×1），package.json 的 name 分别为 @local/session-context-panel、-2、-3，说明改版是以新包身份发布的"
  - type: led_to
    target: know-ws-theory-gate-tiering
    evidence: "theory-gate-3/package.json:2 name=@local/dsh-theory-gate-3, version=3.0.0 —— 版本号进包名是同一纪律的体现（v3 与 v1 并存于目录名而非文件内开关）"
---

## 发生了什么

在 DSH 里改插件行为时，**改文件不等于生效**：

1. **已安装插件的 JS 不热加载**——改了 `index.js` 之后，运行中的会话仍跑旧代码；要生效必须重启 DSH，或把插件以**新的包身份**（新 name / 新 version）重新安装。
2. 工作区因此留下了同一插件的**三个并列包**：

| 目录 | package name | version | 文件数 |
|---|---|---|---|
| `session-context-panel` | `@local/session-context-panel` | — | 7 |
| `session-context-panel-2` | `@local/session-context-panel-2` | — | 7 |
| `session-context-panel-3` | `@local/session-context-panel-3` | 1.3.0 | 7 |

三者结构完全相同（各 7 文件：`index.js`/`client.js`/`package.json`×3 计数含 locale、`icon.svg`、`cordis.patch.yml`）。`theory-gate-3` 同样把版本写进了包名（`@local/dsh-theory-gate-3`, `3.0.0`）。

3. **客户端插件的边界**：client 侧改动只有在 `pnpm run dev:web` 同时运行时才会被 HMR 接收并自动重载；否则必须重建 Web 产物并刷新既有页面。启动另一个服务器不会更新当前 GUI。

## 根因（不是表象）

DSH 的插件装载是「按包身份装配」的：bundles/patch 在装配期解析一次，运行期不再重新 import 插件模块。文件改动没有触发重新装配的通道，于是「改代码」必须被表达成「换身份 + 重新装配」。这不是 bug，而是装配模型（`dsh.bundle.patch` + client `inject`）的必然结果。

## 代价

- 每个插件版本在工作区留一份完整副本（这里是 3 份 × 7 文件），磁盘与心智成本都翻倍。
- 不能靠「改了就说好了」验收——必须重启/重装后**重新观察行为**才作数（本会话的理论闸门连拦三次，就是运行期仍跑旧装配的直接证据）。
- client 侧若忘记重建，会出现「服务端已改、页面没变」的假象。

## 下次怎么做

1. 改插件前先决定：是**重启**，还是**升版本重装**；不要指望改文件立即生效。
2. 改 client 插件确认 `pnpm run dev:web` 在跑；否则显式重建 + 刷新页面后再判断。
3. 保留「改名后的新目录」作为版本台账（本项目的三个并列目录已经在起这个作用），不要覆盖旧目录——否则无法对照哪一版在跑。

## 当时的现场证据

- `session-context-panel/`、`session-context-panel-2/`、`session-context-panel-3/` 三个目录并存，各 7 文件（`Get-ChildItem` 实测，最后修改 2026-10-30 18:41 / 18:43 / 18:44——三个版本在三分钟内连续落盘）
- `session-context-panel-3/package.json:2-3` `"name": "@local/session-context-panel-3", "version": "1.3.0"`
- `theory-gate-3/package.json:2-3` `"name": "@local/dsh-theory-gate-3", "version": "3.0.0"`
- 本条经验的另一半（“重启或改包身份”）同时记录在长期记忆主题 `dsh-plugin-restart-no-hot-reload` 中，可与目录物证互相印证