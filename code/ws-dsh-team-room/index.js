/**
 * dsh-team-room —— 给 DSH 持久团队加一层「共享房间」。
 *
 * 动机：ctx.agentTeams 原本是星形结构，成员之间不能直接说话，
 * 只能「成员 → Lead → 成员」靠 Lead 人工转述。本插件把一次发言变成：
 * 先落房间流，再主动投递给房间里**除发送者本人**以外的全体成员。
 * 成员之间于是可以互相触发 —— 房间的全部价值就在于去掉 Lead 这个中转人。
 *
 * 房间粒度是会话：键 = tryMembership(agent).root.id，teammate 与 lead 同键（I1）。
 *
 * 开关权限是刻意不对称的（依据 skill `cordis-plugin-development` 的
 * references/user-actions.md §5「放松策略类动作属于用户专属」）：
 *   - 打开房间 = 一条发言唤醒房间里所有其他成员（1:all 放大）→ **只能由用户**
 *     在本会话执行 /room on；模型侧工具不提供 on。
 *   - 关闭房间 / 查看状态 = 收缩活动，模型可自行调用。
 * 开关状态按会话落盘，进程重启后保持；房间**转录**只在内存里（重启即清空）。
 *
 * Host-only、纯 ESM、除 node: 内置模块外零外部依赖。
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'

export const name = 'team-room'
export const inject = ['agentTeams', 'tools', 'commands', 'webServer', 'agents', 'systemPrompt']

/** 可调参数。cordis.patch.yml 目前没写 config，所以 apply 必须容忍 config === undefined。 */
const DEFAULTS = Object.freeze({
  maxFanout: 8, // 单次发言的投递上限，防 A→B、C 互相唤醒的指数爆炸（R1）
  maxPostsPerMinute: 12, // 每房间每分钟发言上限（令牌桶），硬压广播风暴
  summaryCount: 5, // 每次投递附带的房间最近条数（I4）
  maxHistory: 50, // 房间流保留条数，防内存无界
  maxTextChars: 4000, // 单条发言字符上限，超限拒绝而不是截断
  maxSummaryChars: 600, // 摘要/默认读取里每条发言的字符上限
  logLines: 20, // /room log 默认显示条数
  readLimit: 20, // room_read 单次默认返回条数（防止一次灌爆调用方上下文）
})

const DSH_HOME = process.env.DSH_HOME || path.join(os.homedir(), '.dsh')
const STORE_DIR = path.join(DSH_HOME, 'team-room', 'sessions')

/**
 * 单条 Team 消息的字节预算。服务端的计量口径是
 * `Buffer.byteLength(JSON.stringify(content))`，且 content 里**含**它自己加的
 * 「Team message from X:」抬头（实测 agent-team 源码 :1593-1597）。
 * 所以这里逐字同构地量整份 content，而不是自己估一个常量余量。
 */
const MAX_WIRE_BYTES = 65536
const headerBlock = (name) => ({ type: 'text', text: `Team message from ${name}:` })

/** 按服务端口径量一份 content 实际占用的字节。 */
const wireBytesOf = (blocks) => {
  const payload = JSON.stringify(blocks)
  return typeof Buffer === 'undefined'
    ? new TextEncoder().encode(payload).length
    : Buffer.byteLength(payload, 'utf8')
}

const reason = (error) => (error instanceof Error ? error.message : String(error))

const clip = (text, limit) => {
  const chars = [...text]
  if (chars.length <= limit) return text
  return `${chars.slice(0, limit).join('')}…（截断 ${chars.length - limit} 字）`
}

/**
 * exec.signal 必须是真 AbortSignal：sendMessage 内部会做
 * AbortSignal.any([request.signal, lifecycle.signal])，拿到 undefined 会直接抛。
 */
const signalOf = (value) => (value instanceof AbortSignal ? value : new AbortController().signal)

// ---- 客户端控制条与 Host 之间的桥 ----

const ROUTE_PATH = '/team-room'

/** 给浏览器回 JSON。路由是插件的对外面，必须自带 CORS 与 no-store。 */
function sendJson(res, status, value) {
  const body = Buffer.from(JSON.stringify(value), 'utf8')
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': String(body.length),
    'cache-control': 'no-store',
    'access-control-allow-origin': '*',
    'access-control-allow-headers': 'content-type',
    'access-control-allow-methods': 'GET, POST, OPTIONS',
  })
  res.end(body)
}

/** 有上限地读请求体，防止一个畸形请求把内存吃掉。 */
async function readBody(req) {
  const chunks = []
  let size = 0
  for await (const chunk of req) {
    size += chunk.length
    if (size > 64 * 1024) throw new Error('request body too large')
    chunks.push(chunk)
  }
  if (chunks.length === 0) return {}
  return JSON.parse(Buffer.concat(chunks).toString('utf8'))
}

// ---- 开关的按会话持久化（照 session-context-panel-3 的原子写先例） ----

/** 一个文件系统安全、无碰撞的每会话文件名。 */
function storeKey(sessionId) {
  const id = String(sessionId ?? '')
  return /^[A-Za-z0-9_-]{1,128}$/.test(id) ? id : createHash('sha256').update(id).digest('hex')
}

const switchFileFor = (sessionId) => path.join(STORE_DIR, `${storeKey(sessionId)}.json`)

/** 读开关；任何异常一律回退「关」，绝不让坏文件把插件弄挂。 */
function readPersistedEnabled(sessionId) {
  try {
    const raw = JSON.parse(fs.readFileSync(switchFileFor(sessionId), 'utf8'))
    return raw?.enabled === true
  } catch {
    return false
  }
}

/** 原子写开关：先写同目录临时文件再 rename，避免半截 JSON。 */
function writePersistedEnabled(sessionId, enabled, log) {
  try {
    fs.mkdirSync(STORE_DIR, { recursive: true })
    const target = switchFileFor(sessionId)
    const tmp = `${target}.${process.pid}.tmp`
    fs.writeFileSync(tmp, JSON.stringify({ enabled: enabled === true }), 'utf8')
    fs.renameSync(tmp, target)
    return true
  } catch (error) {
    // 落盘失败不改内存语义，但要留痕：用户看到的开关仍是有效的会话内状态。
    log?.warn?.(`team-room: 开关落盘失败（会话 ${sessionId}）：${reason(error)}`)
    return false
  }
}

// ---- 整间房的持久化（本轮新增；旧的「开关文件」保留为迁移回退，故意不删） ----

const ROOM_DIR = path.join(DSH_HOME, 'team-room', 'rooms')
const roomFileFor = (sessionId) => path.join(ROOM_DIR, `${storeKey(sessionId)}.json`)

/**
 * 读整间房。顺序：新文件 → 旧的开关文件（只取 enabled）→ 默认关。
 *
 * 旧文件**故意不删**：升级的那一瞬间，如果新文件还不存在而回退失败，
 * 用户已经点过的开关会被静默重置为「关」——那等于把用户的操作丢掉。
 * 任何异常一律回退，绝不让坏文件把插件弄挂。
 */
function readPersistedRoom(sessionId) {
  try {
    const raw = JSON.parse(fs.readFileSync(roomFileFor(sessionId), 'utf8'))
    if (raw !== null && typeof raw === 'object') {
      const entries = Array.isArray(raw.entries)
        ? raw.entries.filter((e) => e !== null && typeof e === 'object')
        : []
      return {
        enabled: raw.enabled === true,
        nextSeq: Number.isSafeInteger(raw.nextSeq) && raw.nextSeq >= 1 ? raw.nextSeq : entries.length + 1,
        posted: Number.isSafeInteger(raw.posted) && raw.posted >= 0 ? raw.posted : entries.length,
        entries,
      }
    }
  } catch {
    // 落到旧文件
  }
  return { enabled: readPersistedEnabled(sessionId), nextSeq: 1, posted: 0, entries: [] }
}

/**
 * 原子写整间房：同目录临时文件 + rename（照同工作区已装插件
 * session-context-panel-3/index.js:78-84 的原子写先例）。
 * budget（令牌桶）**不落盘**：它是瞬态限流状态，落盘会让「重启后满血」
 * 变成「重启后带着旧的令牌数」，语义更糟。
 */
function writePersistedRoom(sessionId, room, log) {
  try {
    fs.mkdirSync(ROOM_DIR, { recursive: true })
    const target = roomFileFor(sessionId)
    const tmp = `${target}.${process.pid}.tmp`
    fs.writeFileSync(tmp, JSON.stringify({
      enabled: room.enabled === true,
      nextSeq: room.nextSeq,
      posted: room.posted,
      entries: room.entries,
    }), 'utf8')
    fs.renameSync(tmp, target)
    return true
  } catch (error) {
    // 落盘失败是静默的（用户看不见写盘），所以必须留痕 + 由调用方把 persisted 带出去。
    log?.warn?.(`team-room: 房间落盘失败（会话 ${sessionId}）：${reason(error)}`)
    return false
  }
}

export function apply(ctx, config) {
  const cfg = normalizeConfig(ctx, config)

  /**
   * 房间状态。key = 团队根 Agent 的 id（I1）；懒创建，首次触碰时从磁盘恢复开关。
   * nextSeq（下一条编号，1 起）与 posted（累计发言数）分开维护。
   * budget 是每房间令牌桶，用来硬压 A↔B↔C 的往返放大（R1）。
   */
  const rooms = new Map()

  const roomFor = (key) => {
    let room = rooms.get(key)
    if (room === undefined) {
      // 首次触碰时从磁盘恢复整间房（转录 + 序号 + 开关）；读不到就走默认。
      const persisted = readPersistedRoom(key)
      room = {
        key,
        enabled: persisted.enabled,
        nextSeq: persisted.nextSeq,
        posted: persisted.posted,
        entries: persisted.entries.slice(-cfg.maxHistory),
        budget: { tokens: cfg.maxPostsPerMinute, at: Date.now() },
      }
      rooms.set(key, room)
    }
    return room
  }

  /** 令牌桶：补满速率 = maxPostsPerMinute/分钟，上限 = maxPostsPerMinute。 */
  const takeToken = (room) => {
    const now = Date.now()
    const elapsed = now - room.budget.at
    if (elapsed > 0) {
      room.budget.tokens = Math.min(cfg.maxPostsPerMinute, room.budget.tokens + (elapsed / 60000) * cfg.maxPostsPerMinute)
      room.budget.at = now
    }
    if (room.budget.tokens < 1) return false
    room.budget.tokens -= 1
    return true
  }

  /** 只做身份解析，不看开关：on/off/status 这些控制面必须在关闭时也能用。 */
  const identify = (agent) => {
    if (agent === undefined) {
      return { ok: false, error: '拿不到调用方 agent：本功能只能在持久团队的成员会话里使用（exec.agent / invocation.agent 缺失）。' }
    }
    // R6：tryMembership 可能返回 undefined（非团队成员、非团队子代理、过期身份），
    // 必须先判空，绝不能直接取 .root.id。
    const membership = ctx.agentTeams.tryMembership(agent)
    if (membership === undefined) {
      return { ok: false, error: '当前会话不属于任何活跃的 DSH 持久团队（agentTeams），共享房间不可用。' }
    }
    // I1：teammate 的 membership.root 就是 Lead 的 Agent；Lead 的 root 是自己。
    // 两边算出的键相同，所以归到同一个房间。
    const key = String(membership.root?.id ?? '')
    // 用户要求「每个会话独立开关」：键必须能唯一标识团队所属会话。
    // 解析不出键时宁可明确报错，也不能把所有会话挤进同一个 "undefined" 房间。
    if (key === '' || key === 'undefined' || key === 'null') {
      return { ok: false, error: '无法解析房间键：团队根 Agent 缺少可用 id。为避免跨会话串台，本次操作已拒绝。' }
    }
    return { ok: true, membership, key, room: roomFor(key) }
  }

  /**
   * 房间内容操作的前置检查（I2）。
   * 非团队会话、房间未开启一律返回结构化错误，绝不抛异常、绝不静默降级。
   */
  const requireRoom = (agent, action) => {
    const who = identify(agent)
    if (!who.ok) return who
    if (!who.room.enabled) {
      return {
        ok: false,
        error: `${action}：房间未开启（会话 ${who.key}）。房间只能由用户在本会话执行 /room on 打开；`
          + '关闭状态下既不记录、也不投递。',
      }
    }
    return who
  }

  /**
   * 开关的唯一实现（user-actions.md §3/§4：不要在 UI 路径和工具路径各维护一份逻辑）。
   * 这里只负责「改」，**不负责判权限** —— 权限门在各自的调用方，
   * 因为人类命令面允许 on，模型工具面只允许 off/status（I6）。
   */
  const setEnabled = (who, enabled) => {
    who.room.enabled = enabled === true
    // 旧的开关文件继续写（保持上一轮已验证的行为），同时写整间房。
    writePersistedEnabled(who.key, who.room.enabled, ctx.logger)
    const persisted = writePersistedRoom(who.key, who.room, ctx.logger)
    return { ok: true, room: who.key, enabled: who.room.enabled, persisted }
  }

  /** I4：投递正文 = 新发言 + 房间最近 N 条摘要（成员被唤醒前是 inactive，没有上下文）。 */
  function composeBody(entry, history, omitted, cfg_) {
    const lines = history.map((e) => `#${e.seq} ${e.from}：${clip(e.text, cfg_.maxSummaryChars)}`)
    const tail = lines.length === 0
      ? '—— 房间更早的记录：无 ——'
      : `—— 房间最近 ${lines.length} 条${omitted > 0 ? `（长度受限，省略更早 ${omitted} 条）` : ''} ——\n${lines.join('\n')}`
    return `【共享房间 · ${entry.from} 的第 ${entry.seq} 条发言】\n\n${entry.text}\n\n${tail}`
  }

  /**
   * 一次发言的完整路径：算目标并判上限 → 取令牌 → 量字节 → 落房间流 → 逐一投递。
   * 顺序是刻意排的：R1 要求超限/超速率时「拒绝新发言」，所以这些判定都在落记录之前，
   * 免得先落记录再截断投递——被截掉的成员会以为房间是安静的。
   * 而一旦开始投递，单个目标失败不回滚已落记录（I3）。
   */
  async function post(agent, signal, who, rawText, options) {
    const text = typeof rawText === 'string' ? rawText.trim() : ''
    if (text === '') return { ok: false, error: '发言内容不能为空。' }
    const chars = [...text].length
    if (chars > cfg.maxTextChars) {
      return {
        ok: false,
        error: `发言 ${chars} 字，超过 config.maxTextChars=${cfg.maxTextChars}；请拆分后再发（房间不做静默截断）。`,
      }
    }

    const { membership, key, room } = who

    // I7：先取令牌。超速率时这次发言整体不落记录、不投递。
    if (!takeToken(room)) {
      return {
        ok: false,
        error: `本房间发言速率超过 config.maxPostsPerMinute=${cfg.maxPostsPerMinute}（当前令牌 ${room.budget.tokens.toFixed(2)}）；`
          + '已拒绝本次发言，避免成员之间往返唤醒放大成风暴。稍后重试。',
        rateLimitPerMinute: cfg.maxPostsPerMinute,
      }
    }

    const senderName = membership.name
    let members
    try {
      // listMembers 是同步返回数组；这里 await 只为统一吞掉同步抛错，无副作用。
      members = await ctx.agentTeams.listMembers(agent)
    } catch (error) {
      // 前置失败：此时还没落记录，可以整体重试。这与 I3 的「投递失败不回滚」是两回事。
      return { ok: false, error: `读取团队成员失败，本次发言未落记录：${reason(error)}` }
    }

    // 目标清单：排除发送者本人（服务端对自投递抛 TEAM_SELF_MESSAGE），只保留 listMembers 给出的 name。
    const callerId = String(agent?.id ?? '')
    const seen = new Set()
    const others = []
    for (const member of members) {
      if (member.name === senderName) continue
      if (callerId !== '' && String(member.id) === callerId) continue // 按 id 再排一次自己
      if (seen.has(member.name)) continue // 去重：重复行只投一次
      seen.add(member.name)
      others.push(member)
    }

    /**
     * 路由（照 Blueprint 的「汇报只送一次 + 结果层ly往回并」改的）。
     *
     * 旧行为是**无条件 1:all 广播** —— 那样一次发言的边集恒等于 (members ∖ sender) ∖ rejected，
     * 完全可由 /state.members[].status 推导出来，信息量为零；代价是每次发言唤醒全体成员，
     * 成员之间往返唤醒会放大成风暴。
     *
     * 新行为：目标必须是**被选出来的**。
     *   - 显式 to 含 '*'      → 全体广播（旧行为的显式版本，仍可达）
     *   - 显式 to 含具体名字  → 定向投递
     *   - 不带 to + 发送者是 teammate → 向上汇报给 lead（一次投递，不是 N-1 次）
     *   - 不带 to + 发送者是 lead     → 向下传达给全体（lead 对团队说话本来就是全体）
     * role 是权威字段，不用名字猜谁是 lead。
     */
    const wanted = Array.isArray(options?.to)
      ? options.to.map((t) => String(t).trim()).filter((t) => t !== '')
      : []
    let targets
    let route
    if (wanted.includes('*')) {
      targets = others
      route = 'broadcast'
    } else if (wanted.length > 0) {
      targets = others.filter((m) => wanted.includes(m.name))
      route = 'directed'
      if (targets.length === 0) {
        return {
          ok: false,
          error: `to 里的名字都不在房间里。你要找的：${wanted.join('、')}；房间里可用的：${others.map((m) => m.name).join('、') || '（只有你自己）'}。`,
          available: others.map((m) => m.name),
        }
      }
    } else if (membership.role === 'lead') {
      targets = others
      route = 'down'
    } else {
      targets = others.filter((m) => m.role === 'lead')
      route = 'up'
      if (targets.length === 0) {
        return {
          ok: false,
          error: '默认汇报需要一个 lead 角色的成员，但房间里找不到。请显式用 to 指定目标。',
          available: others.map((m) => m.name),
        }
      }
    }

    // R1：扇出上限。超限直接拒绝本次发言，而不是部分投递。
    if (targets.length > cfg.maxFanout) {
      return {
        ok: false,
        error: `本次需要投递给 ${targets.length} 个成员，超过 config.maxFanout=${cfg.maxFanout}；`
          + '已拒绝本次发言（不做部分投递，避免成员被静默漏掉）。',
        targets: targets.map((member) => member.name),
        fanoutLimit: cfg.maxFanout,
      }
    }

    // I3 第一步：先把记录定好（seq 在落盘前定好，投递阶段失败不回滚）。
    // to / route / needs 都落进条目本身：**意图与结果都要留**，
    // 但「目标是意图」，它比「投递结果」稳定，是连线图更可靠的数据源。
    const seq = room.nextSeq
    const needs = typeof options?.needs === 'string' ? options.needs.trim().slice(0, cfg.maxSummaryChars) : ''
    const entry = {
      seq,
      at: new Date().toISOString(),
      from: senderName,
      role: membership.role,
      text,
      to: targets.map((m) => m.name),
      route,
      needs,
    }
    const history = room.entries.slice(-cfg.summaryCount) // 只取这条之前的最近 N 条，避免正文自我重复

    // 字节预算：按服务端口径（含服务端抬头）整份量。装不下就分段丢掉最旧的摘要；
    // 丢光还装不下就明确拒绝，绝不做静默截断正文。
    let keep = history.length
    let omitted = 0
    let body = composeBody(entry, history, omitted, cfg)
    while (wireBytesOf([headerBlock(senderName), { type: 'text', text: body }]) > MAX_WIRE_BYTES && keep > 0) {
      keep -= 1
      omitted = history.length - keep
      body = composeBody(entry, history.slice(history.length - keep), omitted, cfg)
    }
    const bodyBytes = wireBytesOf([headerBlock(senderName), { type: 'text', text: body }])
    if (bodyBytes > MAX_WIRE_BYTES) {
      return {
        ok: false,
        error: `本条发言按服务端口径共 ${bodyBytes} 字节，超过预算 ${MAX_WIRE_BYTES} 字节；已拒绝（未落记录）。`,
      }
    }

    room.entries.push(entry)
    if (room.entries.length > cfg.maxHistory) {
      room.entries.splice(0, room.entries.length - cfg.maxHistory)
    }
    room.nextSeq = seq + 1
    room.posted += 1

    // D2：落盘在**投递之前**。房间记录先于投递确认落地，这样即使投递全失败，
    // 重启后仍能看到「它说过、但没人收到」——这正是 I3 有意选择的失败模式。
    const persisted = writePersistedRoom(key, room, ctx.logger)

    // I3 第二步：逐一投递。单个目标失败只记进 rejected，不回滚已落记录。
    const delivered = []
    const rejected = []
    for (const member of targets) {
      try {
        const accepted = await ctx.agentTeams.sendMessage(agent, {
          target: member.name, // R3
          // ContentBlock 就是 { type:'text', text }；服务端会自己加「Team message from X:」抬头，
          // 所以正文里不再重复发送者标注。必须是可 structuredClone 的纯数据。
          content: [{ type: 'text', text: body }],
          signal,
        })
        delivered.push({ target: member.name, status: member.status, messageId: accepted?.messageId ?? null })
      } catch (error) {
        // 常见拒绝原因：目标 phase 不是 active（resolveActiveMember 抛 TEAM_MEMBER_NOT_FOUND）。
        rejected.push({ target: member.name, status: member.status, reason: reason(error) })
      }
    }

    // 发送者本人永远不会出现在 delivered / rejected 里（R2 可观测）。
    return {
      ok: true, room: key, seq, from: senderName, posted: room.posted,
      route, to: entry.to, needs: entry.needs, persisted,
      delivered, rejected, fanoutLimit: cfg.maxFanout, wireBytes: bodyBytes,
    }
  }

  const formatPost = (result) => {
    const lines = [`已落房间 #${result.seq}（会话 ${result.room}，来自 ${result.from}）。`]
    const total = result.delivered.length + result.rejected.length
    if (total === 0) {
      lines.push('房间内没有其他成员，本次只落了记录、没有投递。')
    } else {
      lines.push(`投递成功 ${result.delivered.length} 个：${result.delivered.map((d) => d.target).join('、') || '（无）'}`)
    }
    if (result.rejected.length > 0) {
      lines.push(`被拒 ${result.rejected.length} 个：${result.rejected.map((d) => `${d.target}（${d.reason}）`).join('；')}`)
    }
    return lines.join('\n')
  }

  const logText = (room) => {
    if (room.entries.length === 0) return `房间（会话 ${room.key}）目前没有任何记录。`
    const tail = room.entries.slice(-cfg.logLines)
    const count = room.entries.length > tail.length
      ? `共 ${room.entries.length} 条，显示最近 ${tail.length} 条`
      : `共 ${room.entries.length} 条`
    return [
      `房间 ${room.key}（${count}）`,
      ...tail.map((e) => `#${e.seq} [${e.at}] ${e.from}：${clip(e.text, cfg.maxSummaryChars)}`),
    ].join('\n')
  }

  const statusText = async (agent, who) => {
    const lines = [
      `共享房间（会话 ${who.key}）：${who.room.enabled ? '开' : '关'}`,
      `累计发言 ${who.room.posted} 条，保留 ${who.room.entries.length}/${cfg.maxHistory} 条，下一条编号 #${who.room.nextSeq}`,
      `扇出上限 maxFanout=${cfg.maxFanout}，速率上限 ${cfg.maxPostsPerMinute}/分钟（当前令牌 ${who.room.budget.tokens.toFixed(2)}）`,
      `每次投递附带最近 ${cfg.summaryCount} 条摘要`,
    ]
    try {
      const members = await ctx.agentTeams.listMembers(agent)
      lines.push(`房间成员 ${members.length} 个：${members.map((m) => `${m.name}(${m.role}/${m.status})`).join('、')}`)
    } catch (error) {
      lines.push(`成员列表读取失败：${reason(error)}`)
    }
    if (!who.room.enabled) {
      lines.push('（关闭状态：room_post / room_read / /room say / /room log 都会返回明确错误）')
    }
    return lines.join('\n')
  }

  /**
   * 房间状态的统一投影（推导 D4）：HTTP /state 与模型面 status 共用同一份计算，
   * 避免两条路径各算一份、各自漂移。
   */
  const describeRoom = async (agent) => {
    const who = identify(agent)
    if (!who.ok) return { ok: false, error: who.error }
    let members
    try {
      members = await ctx.agentTeams.listMembers(agent)
    } catch (error) {
      return { ok: false, error: `读取团队成员失败：${reason(error)}` }
    }
    return {
      ok: true,
      room: who.key,
      enabled: who.room.enabled,
      posted: who.room.posted,
      retained: who.room.entries.length,
      nextSeq: who.room.nextSeq,
      maxPostsPerMinute: cfg.maxPostsPerMinute,
      members: members.map((m) => ({ name: m.name, role: m.role, status: m.status })),
    }
  }

  // ---- 浏览器控制条的 Host 面 ----
  // 这条路由**只由用户点击触发**，因此允许 enabled:true —— 它属于人类操作面，
  // 与 /room on 同权；模型侧的 room_control 仍然只给 off/status。
  // 注意：路由带 CORS *（与同环境已装先例一致），本机其他进程也能直接 POST。
  // 这道闸门防的是模型，不是本机程序。
  ctx.on('webserver/index-inject', (table) => {
    try {
      table.push({ kind: 'global', name: '__DSH_TEAM_ROOM_ORIGIN__', value: ctx.webServer.getOrigin() })
    } catch {
      // 监听器未绑定时也不能让页面起不来。
    }
  })

  ctx.effect(() => ctx.webServer.register({
    kind: 'prefix',
    path: ROUTE_PATH,
    async handler(req, res) {
      try {
        const url = new URL(req.url ?? '/', 'http://localhost')
        if (req.method === 'OPTIONS') {
          sendJson(res, 204, {})
          return
        }
        if (req.method === 'GET' && url.pathname.endsWith('/state')) {
          const agent = ctx.agents.get(url.searchParams.get('sessionId') ?? '')
          if (agent === undefined) {
            sendJson(res, 400, { ok: false, error: '该会话当前不是活跃 agent，读不到房间状态。' })
            return
          }
          const value = await describeRoom(agent)
          sendJson(res, value.ok ? 200 : 400, value)
          return
        }
        if (req.method === 'POST' && url.pathname.endsWith('/set')) {
          const body = await readBody(req)
          const sessionId = String(body?.sessionId ?? '')
          const agent = ctx.agents.get(sessionId)
          if (agent === undefined) {
            sendJson(res, 400, { ok: false, error: `会话 ${sessionId || '(空)'} 当前不是活跃 agent，切不了房间开关。` })
            return
          }
          if (typeof body?.enabled !== 'boolean') {
            sendJson(res, 400, { ok: false, error: 'set 需要 { sessionId: string, enabled: boolean }。' })
            return
          }
          // 复用同一份开关实现（user-actions.md §3/§4：一个操作只能有一份逻辑）。
          const who = identify(agent)
          if (!who.ok) {
            sendJson(res, 400, { ok: false, error: who.error })
            return
          }
          setEnabled(who, body.enabled)
          const value = await describeRoom(agent)
          sendJson(res, value.ok ? 200 : 400, value)
          return
        }
        if (req.method === 'GET' && url.pathname.endsWith('/team')) {
          // 读团队名册。与 /state 一样复用 identify，不自己重算团队归属
          // （user-actions.md §3/§4：一个操作只能有一份逻辑）。
          const agent = ctx.agents.get(url.searchParams.get('sessionId') ?? '')
          if (agent === undefined) {
            sendJson(res, 400, { ok: false, error: '该会话当前不是活跃 agent，读不到团队名册。' })
            return
          }
          const who = identify(agent)
          if (!who.ok) {
            sendJson(res, 400, { ok: false, error: who.error })
            return
          }
          let members
          try {
            members = await ctx.agentTeams.listMembers(agent)
          } catch (error) {
            sendJson(res, 400, { ok: false, error: `读取团队成员失败：${reason(error)}` })
            return
          }
          sendJson(res, 200, {
            ok: true,
            room: who.key,
            enabled: who.room.enabled,
            posted: who.room.posted,
            callerName: who.membership.name,
            // 可选字段一律收敛到 null：JSON.stringify 会静默丢掉 undefined，
            // 前端拿到的形状会随数据抖动（上一轮 room_read 的 lossless-JSON 缺陷同源）。
            // TeamMemberView.id 就是 SessionId，前端可直接拿去 openSession。
            members: members.map((m) => {
              // 该成员最近一次进房间的汇报 —— 这是「连线」与「需要你」的数据源。
              const last = [...who.room.entries].reverse().find((e) => e.from === m.name)
              const needs = last !== undefined && typeof last.needs === 'string' && last.needs !== '' ? last.needs : null
              return {
                id: String(m.id),
                name: m.name,
                role: m.role,
                status: m.status,
                description: m.description ?? null,
                provider: m.provider ?? null,
                context: m.context ?? null,
                model: m.model ?? null,
                diagnostics: [...(m.diagnostics ?? [])],
                lastReport: last === undefined
                  ? null
                  : {
                    seq: last.seq,
                    to: [...(last.to ?? [])],
                    route: last.route ?? null,
                    needs,
                    at: last.at,
                    text: clip(last.text, cfg.maxSummaryChars),
                  },
                // needsYou 由 Host 一处判定，面板不自己从 status 推（避免两份逻辑漂移）。
                // 语义：该成员最近一次汇报声明了「需要人做什么」。下一次不带 needs 的汇报会把它清掉。
                needsYou: needs !== null,
              }
            }),
          })
          return
        }
        if (req.method === 'POST' && url.pathname.endsWith('/say')) {
          // 定向投递一条消息给某个成员。
          // 注意：这**不是**「开房间」那类放宽授权的动作 —— 模型本来就能用 send_message
          // 做同一件事，所以不设人类专属闸门；I6 的不对称只针对「开房间」。
          const body = await readBody(req)
          const sessionId = String(body?.sessionId ?? '')
          const agent = ctx.agents.get(sessionId)
          if (agent === undefined) {
            sendJson(res, 400, { ok: false, error: `会话 ${sessionId || '(空)'} 当前不是活跃 agent，发不了消息。` })
            return
          }
          const who = identify(agent)
          if (!who.ok) {
            sendJson(res, 400, { ok: false, error: who.error })
            return
          }
          const target = String(body?.target ?? '')
          const text = typeof body?.text === 'string' ? body.text.trim() : ''
          if (target === '') {
            sendJson(res, 400, { ok: false, error: 'say 需要 { target: string }。' })
            return
          }
          if (text === '') {
            sendJson(res, 400, { ok: false, error: '消息内容不能为空。' })
            return
          }
          try {
            const accepted = await ctx.agentTeams.sendMessage(agent, {
              target,
              content: [{ type: 'text', text }],
              // signal 必须是真 AbortSignal：服务端内部会做
              // AbortSignal.any([request.signal, lifecycle.signal])，给 undefined 会直接抛。
              signal: new AbortController().signal,
            })
            sendJson(res, 200, { ok: true, target, messageId: accepted?.messageId ?? null })
          } catch (error) {
            sendJson(res, 400, { ok: false, error: `投递失败：${reason(error)}` })
          }
          return
        }
        if (req.method === 'POST' && url.pathname.endsWith('/wake')) {
          // 批量唤醒（对应 Blueprint 的「Start All」）。
          const body = await readBody(req)
          const sessionId = String(body?.sessionId ?? '')
          const agent = ctx.agents.get(sessionId)
          if (agent === undefined) {
            sendJson(res, 400, { ok: false, error: `会话 ${sessionId || '(空)'} 当前不是活跃 agent，发不了消息。` })
            return
          }
          const who = identify(agent)
          if (!who.ok) {
            sendJson(res, 400, { ok: false, error: who.error })
            return
          }
          const targets = Array.isArray(body?.targets)
            ? body.targets.map((t) => String(t)).filter((t) => t !== '')
            : []
          if (targets.length === 0) {
            sendJson(res, 400, { ok: false, error: 'wake 需要非空的 targets 数组。' })
            return
          }
          const text = typeof body?.text === 'string' && body.text.trim() !== ''
            ? body.text.trim()
            : '继续你的工作。已完成就简要汇报结果；有阻塞就说明卡在哪里。'
          const sent = []
          const failed = []
          for (const target of targets) {
            try {
              const accepted = await ctx.agentTeams.sendMessage(agent, {
                target,
                content: [{ type: 'text', text }],
                signal: new AbortController().signal,
              })
              sent.push({ target, messageId: accepted?.messageId ?? null })
            } catch (error) {
              failed.push({ target, reason: reason(error) })
            }
          }
          sendJson(res, 200, { ok: true, sent, failed })
          return
        }
        if (req.method === 'POST' && url.pathname.endsWith('/stop')) {
          // 打断一个成员**当前这一轮**，且**不清空它待处理的收件箱**（agentTeams.interrupt 的既有语义）。
          // 这是「收缩」动作，与 /set 打开房间（放宽执行面、用户专属，不变量 I6）不同类，
          // 所以这里不设人类闸门；同时模型侧的 room_control 也不提供 interrupt，
          // 避免像上次那样出现「两处权限漂移」。
          const body = await readBody(req)
          const sessionId = String(body?.sessionId ?? '')
          const agent = ctx.agents.get(sessionId)
          if (agent === undefined) {
            sendJson(res, 400, { ok: false, error: `会话 ${sessionId || '(空)'} 当前不是活跃 agent，停不了成员。` })
            return
          }
          const who = identify(agent)
          if (!who.ok) {
            sendJson(res, 400, { ok: false, error: who.error })
            return
          }
          const target = String(body?.target ?? '')
          if (target === '') {
            sendJson(res, 400, { ok: false, error: 'stop 需要 { target: string }。' })
            return
          }
          try {
            const outcome = ctx.agentTeams.interrupt(agent, target)
            sendJson(res, 200, { ok: true, target, previousStatus: outcome?.previousStatus ?? null })
          } catch (error) {
            // 常见原因：interrupt 要求 caller 是 Lead；从 teammate 会话调就会抛。
            sendJson(res, 400, { ok: false, error: `停止失败：${reason(error)}` })
          }
          return
        }
        sendJson(res, 404, { ok: false, error: 'unknown route' })
      } catch (error) {
        sendJson(res, 400, { ok: false, error: reason(error) })
      }
    },
  }), 'team-room client bridge route')

  // ---- 行为前缀：照 Blueprint 的「公共前缀 / 分层前缀」两段式 ----
  // 依据 references/practices.md 原文：
  //   "Register per-agent behavior on `agent.ctx`, obtained in an `agent/created` listener, so it is removed
  //    when that agent is disposed. Wrap it in one `agent.ctx.effect()` and also keep that disposer, keyed by
  //    agent, in your own effect; unloading the plugin does not dispose `agent.ctx` registrations by itself."
  // 所以做两处所有权：agent.ctx.effect 管「agent 销毁时撤销」，perAgentPrefix 管「插件卸载时撤销」。
  //
  // 边界（必须如实说明，不要假装覆盖了）：agent/created 只在**创建**时触发，
  // 所以本插件装上之前就已存在的成员收不到前缀，只有之后新建的成员才有。
  const ROOM_PREFIX_ORDER = 900

  const COMMON_PREFIX = [
    '你是一支常驻 agent 团队的一员，团队有一个共享房间（shared room）。',
    '房间提供三样你在别处拿不到的东西：整合表（房间条目流）、路由（每条发言被投给谁）、以及「需要人」的声明位。',
    '',
    '发言与汇报规则（务必遵守）：',
    '1. 要说话就用 room_post，不要用 send_message 私下找人 —— 房间才是唯一公认的记录。',
    '2. room_post 不带 to 时是「按位置路由」：teammate 的汇报只送给 lead；lead 的发言送给全体。',
    '   这是刻意的。无条件广播会让每条发言唤醒房间里的每一个人，成员之间往返唤醒会放大成风暴。',
    '   只有确实需要全体同时知道时，才显式写 to:["*"]。',
    '3. 要读同一条流用 room_read（支持 limit / sinceSeq 前向翻页 / entrySeq 单取一条全文）。',
    '4. 汇报要能被上级直接使用。每条汇报写清：做了什么、怎么验证的、**没验证什么**、需要人的地方在哪。',
    '5. 需要人做决定或补信息时，填 room_post 的 needs 字段 —— 它会在这张卡片上亮起「需要你」。',
    '   不需要人时不要填；已经解决或不再需要时，发一条不带 needs 的汇报即可清掉。',
    '6. 不要为表态而表态。没有新信息就不要发言 —— 每条发言都会唤醒别人。',
  ].join('\n')

  const LEAD_PREFIX = [
    '你在团队里的角色是 lead（总负责人）。',
    '成员向你汇报。你要判断他们交回的东西能不能用、把结果整合起来、决定下一步派给谁。',
    '你向全体发言也用 room_post（不带 to 即送给全体），但只有确实需要所有人同时行动时才这么做；',
    '否则点名投递给你真正需要知道的人：to:["某人"]。',
    '卡片上一旦出现「需要你」，说明有成员卡住了在等人 —— 优先处理它。',
  ].join('\n')

  const MEMBER_PREFIX = [
    '你在团队里的角色是 teammate（团队成员）。',
    'room_post 不带 to 时，你的发言会**只送给 lead** —— 那是汇报，不是广播。',
    '要跟同伴直接对话或请求协助，点名投递：room_post({ text, to: ["那个成员的名字"] })。',
    '拿到任务先想清楚「怎么算做完」；做完按第 4 条的格式汇报，不要只写「已完成」。',
  ].join('\n')

  const prefixText = (role) => `${COMMON_PREFIX}\n\n${role === 'lead' ? LEAD_PREFIX : MEMBER_PREFIX}`
  const perAgentPrefix = new Map()

  // global: true —— 参考同环境已装插件 session-context-panel-3/index.js:291 对同为
  // Scoped<Agent> 的 agent/pre-step 的用法，作用域事件必须显式 global 才能收到所有 agent 的。
  ctx.on('agent/created', ({ agent }) => {
    try {
      const membership = ctx.agentTeams.tryMembership(agent)
      if (membership === undefined) return // 非团队成员：不注入，保持其它会话干净
      if (perAgentPrefix.has(agent)) return
      // 注意是 agent.ctx.systemPrompt，不是 ctx.systemPrompt：
      // section() 落在「调用它的那个 context 的作用域」上，只有落在 agent.ctx 才只影响这一个成员。
      const disposer = agent.ctx.effect(() => agent.ctx.systemPrompt.section({
        name: 'team-room-behaviour',
        order: ROOM_PREFIX_ORDER,
        text: prefixText(membership.role),
      }), 'team-room behaviour prefix')
      perAgentPrefix.set(agent, disposer)
    } catch (error) {
      // 注入是静默的（界面上完全看不见），失败必须留痕，否则我们会在错误的层反复排查。
      ctx.logger?.warn?.(`team-room: 行为前缀注入失败：${reason(error)}`)
    }
  }, { global: true })

  // 第二处所有权：插件卸载时也要撤销（practices.md 明文要求）。
  ctx.effect(() => () => {
    for (const disposer of perAgentPrefix.values()) {
      try { disposer() } catch { /* 已撤销的重复撤销：忽略 */ }
    }
    perAgentPrefix.clear()
  })

  // ---- /room 命令：人类面。on 只在这里存在（I6 / user-actions.md §5）。 ----
  ctx.effect(() => ctx.commands.register({
    name: 'room',
    description: '本会话的共享房间：成员发言直接投递给其他成员（不经 Lead 中转）',
    input: { hint: 'on | off | status | say <内容> | log' },
    handler: async ({ agent, rawInput, signal }) => {
      try {
        const raw = String(rawInput ?? '').trim()
        const verb = (raw.split(/\s+/)[0] ?? '').toLowerCase()
        const arg = raw.slice(verb.length).trim()

        if (verb === '' || verb === 'status') {
          const who = identify(agent)
          if (!who.ok) return { kind: 'error', text: who.error }
          return { kind: 'success', text: await statusText(agent, who) }
        }

        if (verb === 'on' || verb === 'off') {
          const who = identify(agent)
          if (!who.ok) return { kind: 'error', text: who.error }
          const changed = setEnabled(who, verb === 'on')
          const suffix = changed.persisted ? '' : '（注意：开关落盘失败，重启后可能回到关闭）'
          return {
            kind: 'success',
            text: verb === 'on'
              ? `已打开共享房间（会话 ${who.key}）：之后 room_post / /room say 会把发言直接投递给房间里其他成员。${suffix}`
              : `已关闭共享房间（会话 ${who.key}）：记录保留 ${who.room.entries.length} 条，但不再投递；room_post / room_read 会返回明确错误。${suffix}`,
          }
        }

        if (verb === 'say') {
          const who = requireRoom(agent, '/room say')
          if (!who.ok) return { kind: 'error', text: who.error }
          if (arg === '') return { kind: 'error', text: '/room say 需要发言内容，例如 /room say 大家好，我这边完成了。' }
          const result = await post(agent, signalOf(signal), who, arg)
          return result.ok ? { kind: 'success', text: formatPost(result) } : { kind: 'error', text: result.error }
        }

        if (verb === 'log') {
          const who = requireRoom(agent, '/room log')
          if (!who.ok) return { kind: 'error', text: who.error }
          return { kind: 'success', text: logText(who.room) }
        }

        return { kind: 'error', text: `未知子命令「${verb}」。/room 支持：on | off | status | say <内容> | log` }
      } catch (error) {
        // 命令处理器绝不向外抛：一律转成 { kind:'error' }。
        return { kind: 'error', text: `/room 执行失败：${reason(error)}` }
      }
    },
  }), 'team-room /room command')

  // ---- room_control：模型面。只给 off / status（I6）。 ----
  ctx.effect(() => ctx.tools.register({
    name: 'room_control',
    description:
      'Agent Team sessions only (errors elsewhere). Read or shrink this team\'s shared room. '
      + 'action "off" disables the room; action "status" reports without changing it. '
      + 'Opening the room is deliberately user-only — one post wakes every other member, so the user must run '
      + '/room on in this session; asking for "on" here returns an explicit refusal. '
      + 'The switch belongs to the whole team (keyed by the Lead session), so any member\'s change affects everyone.',
    parameters: {
      type: 'object',
      properties: {
        action: {
          type: 'string',
          enum: ['off', 'status'],
          description: 'off disables the room for this team; status reports the room state without changing it.',
        },
      },
      required: ['action'],
    },
    output: {
      schema: { type: 'object' },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const action = args !== null && typeof args === 'object' ? args.action : undefined
      const who = identify(exec?.agent)
      if (!who.ok) return { ok: false, error: who.error }
      if (action === 'status') {
        // D4：与 HTTP /state 共用同一份投影，避免两条路径各算一份。
        const described = await describeRoom(exec.agent)
        if (!described.ok) return described
        return { ...described, text: await statusText(exec.agent, who) }
      }
      if (action === 'off') return setEnabled(who, false)
      if (action === 'on') {
        return {
          ok: false,
          error: 'room_control 不允许打开房间：一条发言会唤醒房间里所有其他成员（1:all 放大），'
            + '这属于放宽执行面，必须由用户在本会话执行 /room on。模型侧只提供 off 与 status。',
        }
      }
      return { ok: false, error: `room_control 需要 action 为 'off' | 'status'，收到 ${JSON.stringify(action)}。` }
    },
  }), 'team-room room_control tool')

  // ---- room_post：落房间流 → 按路由投递 ----
  ctx.effect(() => ctx.tools.register({
    name: 'room_post',
    description:
      'Agent Team sessions only (errors elsewhere). Post one entry to this team\'s shared room. '
      + 'Routing is explicit and never a default broadcast: with no "to", a teammate\'s entry goes UP to the lead '
      + '(one delivery, not N-1), and the lead\'s entry goes DOWN to every other member. '
      + 'Pass to:["name", ...] to address specific members, or to:["*"] to broadcast to everyone (the expensive, '
      + 'explicit case). Every delivery carries the most recent room entries as context. '
      + 'Pass "needs" to record what you need from a human — that raises the "needs you" flag on this member\'s card. '
      + 'The room must be opened by the user with /room on first.',
    parameters: {
      type: 'object',
      properties: {
        text: { type: 'string', description: 'The message body to post. Must not be empty.' },
        to: {
          type: 'array',
          items: { type: 'string' },
          description:
            'Recipients by member name. Omit to report upward to the lead (teammates) or downward to the team (lead). '
            + 'Use ["*"] to broadcast to every other member — that wakes everyone, so use it only when truly needed.',
        },
        needs: {
          type: 'string',
          description:
            'What you need from the human to continue (a decision, an approval, missing information). '
            + 'Omit when you need nothing. Non-empty raises the "needs you" flag on your card.',
        },
      },
      required: ['text'],
    },
    // output 是必填项：schema 用宽松对象，render 把结果压成文本块（不花 token 缩进）。
    output: {
      schema: { type: 'object' },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const who = requireRoom(exec?.agent, 'room_post')
      if (!who.ok) return { ok: false, error: who.error }
      if (args === null || typeof args !== 'object' || typeof args.text !== 'string') {
        return { ok: false, error: 'room_post 需要一个 { text: string } 参数。' }
      }
      return await post(exec.agent, signalOf(exec?.signal), who, args.text, { to: args.to, needs: args.needs })
    },
  }), 'team-room room_post tool')

  // ---- room_read：读房间流（有界；要全文用 entrySeq 单取一条） ----
  ctx.effect(() => ctx.tools.register({
    name: 'room_read',
    description:
      'Agent Team sessions only (errors elsewhere). Read this team\'s shared room log. '
      + `By default returns the most recent "limit" entries (default ${cfg.readLimit}, capped at ${cfg.maxHistory}), `
      + `each body clipped to ${cfg.maxSummaryChars} characters. Pass "sinceSeq" to page forward from a sequence `
      + 'number (returns the FIRST "limit" matches plus nextSince/hasMore). Pass "entrySeq" to fetch one single '
      + `entry in full (up to ${cfg.maxTextChars} characters). A "limit" that is not an integer >= 1 falls back to `
      + `the default ${cfg.readLimit}. The room must be opened by the user with /room on first.`,
    parameters: {
      type: 'object',
      properties: {
        limit: {
          type: 'integer',
          description: `How many entries to return. Non-integer or < 1 falls back to ${cfg.readLimit}; values above ${cfg.maxHistory} are capped to it.`,
        },
        sinceSeq: {
          type: 'integer',
          description: 'Only entries with seq >= this value, returned from the OLDEST match forward (forward paging). Omit for the most recent entries.',
        },
        entrySeq: {
          type: 'integer',
          description: 'Return exactly this one entry, with its full body (up to maxTextChars). Ignores limit/sinceSeq.',
        },
      },
    },
    output: {
      schema: { type: 'object' },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    async execute(args, exec) {
      const who = requireRoom(exec?.agent, 'room_read')
      if (!who.ok) return { ok: false, error: who.error }
      const { room, key, membership } = who
      const requested = args !== null && typeof args === 'object' ? args : {}
      const base = { room: key, caller: membership.name, posted: room.posted, retained: room.entries.length, nextSeq: room.nextSeq }

      const entrySeq = Number.isInteger(requested.entrySeq) ? requested.entrySeq : undefined
      if (entrySeq !== undefined) {
        const found = room.entries.find((e) => e.seq === entrySeq)
        if (found === undefined) {
          const oldest = room.entries.length > 0 ? room.entries[0].seq : undefined
          const newest = room.entries.length > 0 ? room.entries[room.entries.length - 1].seq : undefined
          return { ok: false, error: `房间（会话 ${key}）没有编号 #${entrySeq} 的发言；当前保留范围 ${oldest ?? '（空）'}…${newest ?? '（空）'}。` }
        }
        return { ok: true, ...base, entry: { ...found }, full: true }
      }

      const limit = Number.isInteger(requested.limit) && requested.limit >= 1
        ? Math.min(requested.limit, cfg.maxHistory)
        : cfg.readLimit
      const sinceSeq = Number.isInteger(requested.sinceSeq) ? requested.sinceSeq : undefined
      const matched = sinceSeq === undefined ? room.entries : room.entries.filter((e) => e.seq >= sinceSeq)
      // 有 sinceSeq 时是「向前翻页」：从最旧的匹配开始取，否则取最近 limit 条。
      const page = sinceSeq === undefined ? matched.slice(-limit) : matched.slice(0, limit)
      const hasMore = page.length < matched.length
      return {
        ok: true,
        ...base,
        entries: page.map((e) => ({
          seq: e.seq, at: e.at, from: e.from, role: e.role,
          text: clip(e.text, cfg.maxSummaryChars),
          // 边数据出口：不与条目共享的字段（route/needs）也一并带出，
          // 让 room_read 与 /team-room/team 两条路径能互相印证。
          to: [...(e.to ?? [])],
          route: e.route ?? null,
          needs: e.needs || null,
        })),
        returned: page.length,
        matched: matched.length,
        effectiveLimit: limit,
        hasMore,
        clippedTo: cfg.maxSummaryChars,
        // 实测踩过的坑：工具返回值必须是 lossless JSON，而 ToolExecutionSuccess.value 的类型是
        // JsonValue = null | boolean | number | string | JsonValue[] | {...} —— **不含 undefined**。
        // 之前这里写 `... : undefined`，导致整个结果被判非法（报 "value is not lossless JSON"），
        // 工具直接不可用。所以没有下一页时让该键**整个缺席**，而不是产出一个 undefined。
        ...(hasMore && page.length > 0 ? { nextSince: page[page.length - 1].seq + 1 } : {}),
      }
    },
  }), 'team-room room_read tool')
}

/** 配置归一：坏值只回退 + 告警，不在加载期抛，免得一个手滑的配置把插件整个弄挂。 */
function normalizeConfig(ctx, raw) {
  const source = raw !== null && typeof raw === 'object' ? raw : {}
  const read = (key) => {
    const value = source[key]
    if (value === undefined) return DEFAULTS[key]
    const number = Number(value)
    if (Number.isSafeInteger(number) && number >= 1) return number
    ctx.logger?.warn?.(`team-room: config.${key}=${String(value)} 不是正整数，回退到默认值 ${DEFAULTS[key]}`)
    return DEFAULTS[key]
  }
  const summaryCount = read('summaryCount')
  return {
    maxFanout: read('maxFanout'),
    maxPostsPerMinute: read('maxPostsPerMinute'),
    summaryCount,
    maxHistory: Math.max(read('maxHistory'), summaryCount),
    maxTextChars: read('maxTextChars'),
    maxSummaryChars: read('maxSummaryChars'),
    logLines: read('logLines'),
    readLimit: read('readLimit'),
  }
}