---
id: know-ws-agent-room-fanout-budget
title: 队友共享房间插件：扇出上限、令牌桶、按服务端口径量字节的实现口径
type: knowledge
status: active
created: 2026-11-01
updated: 2026-11-01
summary: dsh-team-room 把「成员→Lead→成员」的星形转述改成一条发言直接投递给除发送者外的全体成员；为防止互为唤醒导致指数爆炸，硬编码 maxFanout=8、每房间每分钟 12 条（令牌桶）、单条正文 4000 字符（超限拒绝而非截断）、房间流保留 50 条，并按 `Buffer.byteLength(JSON.stringify(content))` 同构量字节预算 65536（含服务端自己加的 "Team message from X:" 抬头）。
tags: [dsh, 插件, 多智能体, 限流, 字节预算]
source_paths:
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/dsh-team-room/index.js
  - C:/Users/<user>/Documents/deepseek-harness/default-workspace/dsh-team-room/package.json
confidence: high
unread: false
extraction:
  read_level: partial
  files_read: 2
  notes: "读了 index.js 前 70 行（共 943 行）+ package.json 全文；投递/落盘/命令实现（71-943）未读"
deletion_readiness: partial
what_would_be_lost: "index.js 全文已逐字保留（含未读的 71-943 行）+ locale/zh.json + patch + icon；删原目录不丢实现。但**本卡未读那 873 行**（投递/落盘/命令实现），若只留卡片不留 code/，投递与限流的具体实现即丢失。"
salvaged_code:
  - code/ws-dsh-team-room/index.js
  - code/ws-dsh-team-room/package.json
  - code/ws-dsh-team-room/cordis.patch.yml
  - code/ws-dsh-team-room/locale/zh.json
relations:
  - type: reused_in
    target: proj-ws-dsh-plugins
    evidence: "package.json:2-6 name=@local/dsh-team-room, version=0.2.0，description 写明 per-session on/off switch above the composer"
  - type: depends_on
    target: know-ws-theory-gate-tiering
    evidence: "两者都是同一批 @local/dsh-* 本地插件：同一 cordis.patch.yml 装配方式（package.json:14-21 dsh.bundle.patch）与同一 DSH_HOME 落盘约定（index.js:41-42 对本插件；theory-gate index.js:26-27）"
---

## 结论

参数表（`index.js:30-39`，`DEFAULTS` 冻结对象）：

| 参数 | 值 | 为什么 |
|---|---|---|
| `maxFanout` | 8 | 单次发言投递上限，防 A→B、C 互相唤醒的指数爆炸 |
| `maxPostsPerMinute` | 12 | 每房间每分钟发言上限（令牌桶），硬压广播风暴 |
| `summaryCount` | 5 | 每次投递附带房间最近 5 条 |
| `maxHistory` | 50 | 房间流保留条数，防内存无界 |
| `maxTextChars` | 4000 | 单条发言字符上限，**超限拒绝而不是截断** |
| `maxSummaryChars` | 600 | 摘要里每条发言的字符上限 |
| `readLimit` | 20 | `room_read` 单次默认返回条数（防灌爆调用方上下文） |

**字节预算的口径**（`index.js:44-59`）：服务端计量的是 `Buffer.byteLength(JSON.stringify(content))`，且 content 里**包含**服务端自己追加的抬头。所以插件逐字复刻同构的测量方式，而不是拍一个余量常量：

```js
const MAX_WIRE_BYTES = 65536
const headerBlock = (name) => ({ type: 'text', text: `Team message from ${name}:` })
const wireBytesOf = (blocks) => {
  const payload = JSON.stringify(blocks)
  return typeof Buffer === 'undefined'
    ? new TextEncoder().encode(payload).length
    : Buffer.byteLength(payload, 'utf8')
}
```

其他要点：

- **房间粒度 = 会话**：键 = `tryMembership(agent).root.id`，teammate 与 lead 同键，所以他们在同一个房间里。
- **开关权限刻意不对称**：打开房间 = 1:all 放大，只能由用户执行 `/room on`；关闭/查看是收缩动作，模型可以自己调（`index.js:11-15`）。
- **持久化边界**：开关状态按会话落盘（重启保持），房间**转录只在内存**（重启即清空）。
- **依赖面**：Host-only、纯 ESM、除 `node:` 内置模块外零外部依赖。

## 成立条件与边界

- 成立：宿主必须提供 `agentTeams`/`tools`/`commands`/`webServer`/`agents`/`systemPrompt` 这几个注入点（`index.js:27`）。
- 边界：`cordis.patch.yml` 没写 config，所以 `apply` 必须容忍 `config === undefined`（`index.js:29`）。
- 边界：`clip()` 按**码位**而不是字节截断（`[...text]` 展开），所以中文不会截半个字（`index.js:63-67`）。
- 边界：`exec.signal` 必须是真 `AbortSignal`——`sendMessage` 内部会做类型检查（`index.js:69-70`）。

## 证据

```js
// index.js:30-39
const DEFAULTS = Object.freeze({
  maxFanout: 8,            // 单次发言的投递上限，防 A→B、C 互相唤醒的指数爆炸（R1）
  maxPostsPerMinute: 12,   // 每房间每分钟发言上限（令牌桶），硬压广播风暴
  summaryCount: 5,         // 每次投递附带的房间最近条数（I4）
  maxHistory: 50,          // 房间流保留条数，防内存无界
  maxTextChars: 4000,      // 单条发言字符上限，超限拒绝而不是截断
  maxSummaryChars: 600,
  logLines: 20,
  readLimit: 20,           // 防止一次灌爆调用方上下文
})
```

```js
// index.js:63-67（按码位截断，避免中文截断半字）
const clip = (text, limit) => {
  const chars = [...text]
  if (chars.length <= limit) return text
  return `${chars.slice(0, limit).join('')}…（截断 ${chars.length - limit} 字）`
}
```

## 副本状态（复制后源仍在变）

本卡的 `code/ws-dsh-team-room/index.js` 在 2026-11-01 首次抢救时为 **41,139 B**；核验时发现原件已被继续编辑为 **53,185 B**（该插件当时仍在开发中），故于 2026-11-02 重新逐字复制：`index.js` 53,185 B / `client.js` 47,366 B / `package.json` 793 B。**结论：对仍在编辑的项目，"忠实副本"只表示"复制那一刻"的状态**；引用副本时应记录 sha256 与时间，否则无法区分「副本被改」与「源后来又变了」。

## 反例 / 已被证伪的相关说法

- 「房间广播不需要限流」：需要。A→B、C 互相唤醒会指数爆炸，这正是 `maxFanout` 与令牌桶存在的原因（`index.js:31-32` 注释）。
- 「自己估一个字节余量就够了」：错。抬头由服务端追加，估错会撞 65536 上限；必须同构量整份 content（`index.js:44-50` 注释）。