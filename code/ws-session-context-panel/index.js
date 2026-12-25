/**
 * Per-session fixed context ("context window" panel above the composer).
 *
 * - The Client half renders a panel above the input box: type the text, press
 *   确认, and every message you send in that session afterwards has it
 *   prepended. A switch keeps the text but stops attaching it, so the same
 *   text can be turned back on later without retyping it.
 * - The Host half stores `{ text, enabled }` per session under
 *   $DSH_HOME/session-prefix/sessions/<sessionId>.json and prepends the text to
 *   every admitted user message in `agent/pre-step` while `enabled` is true
 *   (durable: the accepted batch is what the session logs).
 * - `/context <text>` sets, `/context` shows, `/context on|off|toggle` switches,
 *   `/context clear` deletes. `session_context` offers the same for the model.
 *
 * The Client reads and writes through two small HTTP routes registered on
 * `ctx.webServer`; the routes answer JSON and allow the browser and the
 * Electron page to reach them.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createHash } from 'node:crypto'

export const name = 'session-prefix'
export const inject = ['commands', 'tools', 'webServer']

const DSH_HOME = process.env.DSH_HOME || path.join(os.homedir(), '.dsh')
const STORE_DIR = path.join(DSH_HOME, 'session-prefix', 'sessions')
const MAX_CHARS = 20000
const ROUTE_PATH = '/session-context-panel'

const EMPTY_STATE = Object.freeze({ text: '', enabled: true })

/** One filesystem-safe, collision-free file name per session id. */
function storeKey(sessionId) {
  const id = String(sessionId ?? '')
  return /^[A-Za-z0-9_-]{1,128}$/.test(id) ? id : createHash('sha256').update(id).digest('hex')
}

function jsonFileFor(sessionId) {
  return path.join(STORE_DIR, `${storeKey(sessionId)}.json`)
}

function legacyFileFor(sessionId) {
  return path.join(STORE_DIR, `${storeKey(sessionId)}.txt`)
}

function normalizeState(raw) {
  const text = typeof raw?.text === 'string' ? raw.text : ''
  const enabled = raw?.enabled !== false
  return { text, enabled }
}

/** Read the stored state, migrating a pre-switch `.txt` file when present. */
function readState(sessionId) {
  if (!sessionId) return EMPTY_STATE
  try {
    return normalizeState(JSON.parse(fs.readFileSync(jsonFileFor(sessionId), 'utf8')))
  } catch {
    // Fall through to the legacy text file, if any.
  }
  try {
    const text = fs.readFileSync(legacyFileFor(sessionId), 'utf8')
    const state = { text, enabled: true }
    writeState(sessionId, state)
    try {
      fs.unlinkSync(legacyFileFor(sessionId))
    } catch {
      // Keep the legacy file when it cannot be removed; reads still prefer JSON.
    }
    return state
  } catch {
    return EMPTY_STATE
  }
}

function writeState(sessionId, state) {
  fs.mkdirSync(STORE_DIR, { recursive: true })
  const target = jsonFileFor(sessionId)
  const tmp = `${target}.${process.pid}.tmp`
  fs.writeFileSync(tmp, JSON.stringify(normalizeState(state)), 'utf8')
  fs.renameSync(tmp, target)
}

function clearState(sessionId) {
  for (const file of [jsonFileFor(sessionId), legacyFileFor(sessionId)]) {
    try {
      fs.unlinkSync(file)
    } catch (error) {
      if (error?.code !== 'ENOENT') throw error
    }
  }
}

function normalizeText(raw) {
  const text = String(raw ?? '').replace(/\r\n/g, '\n').trimEnd()
  if (text.trim().length === 0) throw new Error('固定上下文不能为空')
  const length = [...text].length
  if (length > MAX_CHARS) throw new Error(`固定上下文太长（${length} > ${MAX_CHARS} 字）`)
  return text
}

/** Store new text, keeping the current switch state (new entries start on). */
function setText(sessionId, rawText) {
  const text = normalizeText(rawText)
  const current = readState(sessionId)
  const hasCurrent = current.text.trim().length > 0
  const state = { text, enabled: hasCurrent ? current.enabled : true }
  writeState(sessionId, state)
  return { ...state, length: [...text].length }
}

function setEnabled(sessionId, enabled) {
  const current = readState(sessionId)
  if (current.text.trim().length === 0) throw new Error('还没有固定上下文，先写内容再开关')
  const state = { text: current.text, enabled: enabled === true }
  writeState(sessionId, state)
  return state
}

function withContext(message, text) {
  const content = Array.isArray(message?.content) ? message.content : []
  const first = content[0]
  if (first?.type === 'text' && typeof first.text === 'string') {
    if (first.text.startsWith(text)) return message
    return { ...message, content: [{ ...first, text: `${text}\n\n${first.text}` }, ...content.slice(1)] }
  }
  return { ...message, content: [{ type: 'text', text: `${text}\n\n` }, ...content] }
}

function describeState(state) {
  if (!state.text.trim()) {
    return '本会话没有固定上下文。发 /context <内容> 设定，或直接点输入框上方的面板填写。'
  }
  const switchText = state.enabled ? '开（每条消息都会附加）' : '关（内容保留，但暂不附加）'
  return `本会话固定上下文：${[...state.text].length} 字，开关：${switchText}\n\n${state.text}`
}

function parseToggle(word) {
  if (word === 'on' || word === 'enable' || word === 'true') return true
  if (word === 'off' || word === 'disable' || word === 'false') return false
  return undefined
}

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

async function readBody(req) {
  const chunks = []
  let size = 0
  for await (const chunk of req) {
    size += chunk.length
    if (size > MAX_CHARS * 6 + 4096) throw new Error('request body too large')
    chunks.push(chunk)
  }
  if (chunks.length === 0) return {}
  return JSON.parse(Buffer.concat(chunks).toString('utf8'))
}

export function apply(ctx) {
  ctx.effect(() => ctx.commands.register({
    name: 'context',
    description: '查看/设置本会话的固定上下文；on/off 可暂停或恢复附加，内容保留',
    input: { hint: '<内容> | on | off | toggle | clear' },
    handler: ({ agent, rawInput }) => {
      const sessionId = agent?.session?.id
      if (!sessionId) return { kind: 'error', text: '当前会话没有可用的 session id。' }
      const input = String(rawInput ?? '').trim()
      const word = input.toLowerCase()
      try {
        if (!input || word === 'show') return { kind: 'success', text: describeState(readState(sessionId)) }
        if (word === 'clear' || word === 'reset') {
          clearState(sessionId)
          return { kind: 'success', text: '已删除本会话固定上下文。' }
        }
        const toggled = parseToggle(word)
        if (toggled !== undefined) {
          const state = setEnabled(sessionId, toggled)
          return {
            kind: 'success',
            text: toggled
              ? '已打开固定上下文：之后本会话每条消息都会附加它。'
              : '已关闭固定上下文：内容保留，需要时发 /context on 再打开。',
          }
        }
        if (word === 'toggle') {
          const current = readState(sessionId)
          const next = setEnabled(sessionId, !current.enabled)
          return {
            kind: 'success',
            text: next.enabled ? '已打开固定上下文。' : '已关闭固定上下文（内容保留）。',
          }
        }
        const saved = setText(sessionId, input)
        return {
          kind: 'success',
          text: `已更新本会话固定上下文（${saved.length} 字，开关：${saved.enabled ? '开' : '关'}）。`,
        }
      } catch (error) {
        return { kind: 'error', text: error instanceof Error ? error.message : String(error) }
      }
    },
  }), 'session-context-panel command')

  ctx.tools.register({
    name: 'session_context',
    description:
      'Manage the fixed context that can be prepended to every user message in this session. '
      + 'set stores text (and turns attachment on for a new context); enable/disable keep the text but switch attachment; '
      + 'get reads text plus switch state; clear deletes it. Changes apply to every later message.',
    parameters: {
      type: 'object',
      properties: {
        action: {
          type: 'string',
          enum: ['set', 'get', 'enable', 'disable', 'clear'],
          description: 'set stores text, get reads it, enable/disable switch attachment, clear deletes it.',
        },
        text: {
          type: 'string',
          description: 'The fixed context text for set. Multiline text is kept as written (up to 20000 characters).',
        },
      },
      required: ['action'],
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    async execute(args, exec) {
      const sessionId = exec.agent?.session?.id
      if (!sessionId) throw new Error('session_context requires a live session')
      if (args === null || typeof args !== 'object') throw new Error('session_context requires an arguments object with an action')
      switch (args.action) {
        case 'set': {
          if (typeof args.text !== 'string') throw new Error('set requires a text string')
          const saved = setText(sessionId, args.text)
          return `fixed context set (${saved.length} chars, switch ${saved.enabled ? 'on' : 'off'}); applied to every later message in this session`
        }
        case 'get': {
          const state = readState(sessionId)
          return state.text.trim()
            ? `${describeState(state)}\n\nswitch: ${state.enabled ? 'on' : 'off'}`
            : '(no fixed context in this session)'
        }
        case 'enable':
          setEnabled(sessionId, true)
          return 'fixed context switch on: every later message in this session is prefixed'
        case 'disable':
          setEnabled(sessionId, false)
          return 'fixed context switch off: text kept, later messages are not prefixed'
        case 'clear':
          clearState(sessionId)
          return 'fixed context deleted for this session'
        default:
          throw new Error(`unknown action: ${String(args.action)}`)
      }
    },
  })

  ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next()
    try {
      if (!decision || decision.kind !== 'enter') return decision
      const sessionId = payload?.agent?.session?.id
      if (!sessionId) return decision
      const state = readState(sessionId)
      if (!state.enabled || !state.text.trim()) return decision
      let changed = false
      const messages = decision.messages.map((message) => {
        if (message?.source?.kind !== 'user') return message
        const replaced = withContext(message, state.text)
        if (replaced !== message) changed = true
        return replaced
      })
      return changed ? { ...decision, messages } : decision
    } catch {
      return decision
    }
  }, { global: true })

  // Publish the listener origin so the Client half can reach the routes even
  // when the page is loaded from a non-HTTP origin.
  ctx.on('webserver/index-inject', (table) => {
    try {
      table.push({ kind: 'global', name: '__DSH_SESSION_PREFIX_ORIGIN__', value: ctx.webServer.getOrigin() })
    } catch {
      // Keep the page bootable when the listener is not bound yet.
    }
  })

  // Client <-> Host bridge for the panel: one prefix route owned by this fiber,
  // so unloading the plugin really removes it (a bare register() leaks the
  // route and a later instance cannot register the same path).
  try {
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
            const sessionId = url.searchParams.get('sessionId') ?? ''
            const state = readState(sessionId)
            sendJson(res, 200, { ok: true, text: state.text, enabled: state.enabled })
            return
          }
          if (req.method === 'POST' && url.pathname.endsWith('/set')) {
            const body = await readBody(req)
            const sessionId = String(body.sessionId ?? '')
            if (!sessionId) throw new Error('missing sessionId')
            if (body.clear === true) {
              clearState(sessionId)
              sendJson(res, 200, { ok: true, text: '', enabled: true })
              return
            }
            let state = readState(sessionId)
            if (typeof body.text === 'string') state = setText(sessionId, body.text)
            if (typeof body.enabled === 'boolean') state = setEnabled(sessionId, body.enabled)
            sendJson(res, 200, { ok: true, text: state.text, enabled: state.enabled })
            return
          }
          sendJson(res, 404, { ok: false, error: 'unknown route' })
        } catch (error) {
          sendJson(res, 400, { ok: false, error: error instanceof Error ? error.message : String(error) })
        }
      },
    }), 'session-context-panel route')
  } catch (error) {
    ctx.logger?.warn?.(`session-prefix: route registration failed: ${error instanceof Error ? error.message : String(error)}`)
  }
}
