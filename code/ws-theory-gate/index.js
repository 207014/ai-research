/**
 * Adaptive theory gate (v3): per-session theory files.
 *
 * Requirements scale with the task:
 * - read-only commands (single-statement git status/ls/cat/--version…) need none;
 * - docs/data edits need light theory (目标/验证, ≥150 chars, ≥1 ref);
 * - code edits and state-changing commands need standard theory (5 sections, ≥600
 *   chars, 1 code block, ≥3 refs);
 * - ≥3 code files or ≥8 changes in one task escalate to deep theory (≥1200 chars,
 *   2 blocks, ≥5 refs).
 *
 * The theory file is now PER SESSION (`THEORY-<shortSessionId>.md`) so several
 * sessions can share one workspace without overwriting each other's theory or
 * cross-unlocking. A higher tier satisfies lower tiers. Every user message
 * re-locks and resets counters; state persists under $DSH_HOME/theory-gate. No
 * human approval is ever required; `/theory off|on` is the only escape hatch.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export const name = 'theory-gate'
export const inject = ['tools', 'systemPrompt', 'commands']

const DSH_HOME = process.env.DSH_HOME || path.join(os.homedir(), '.dsh')
const STATE_DIR = path.join(DSH_HOME, 'theory-gate')

const TIERS = {
  light: { sections: ['目标', '验证'], minChars: 150, blocks: 0, refs: 1 },
  standard: { sections: ['目标', '假设', '推导', '验证', '风险'], minChars: 600, blocks: 1, refs: 3 },
  deep: { sections: ['目标', '假设', '推导', '验证', '风险'], minChars: 1200, blocks: 2, refs: 5 },
}

/** Tools that change state or write files. Delegation tools are not here: a
 * child's writes still hit this same guard. */
const MUTATING_TOOLS = new Set([
  'write',
  'edit',
  'pwsh',
  'bash',
  'run_code',
  'terminal_open',
  'terminal_send',
  'terminal_signal',
  'terminal_close',
  'mcp__winmcp__FileSystem',
  'mcp__winmcp__MultiEdit',
])

const COMMAND_TOOLS = new Set(['pwsh', 'bash'])

/** Any of these tokens disqualifies a command from the read-only fast path. */
const WRITE_TOKENS = [
  '>', '|', ';', '&', '$(', '`', '\r', '\n',
  'rm ', 'rmdir', 'del ', 'erase ', 'mv ', 'move ', 'cp ', 'copy ',
  'mkdir', 'new-item', 'remove-item', 'set-content', 'add-content',
  'out-file', 'tee', 'invoke-webrequest', 'invoke-restmethod', 'curl', 'wget',
  'ssh ', 'scp ', 'git push', 'git reset', 'git checkout', 'git clean',
  'git branch -d', 'git tag', 'npm install', 'npm i ', 'pnpm add', 'pnpm remove',
  'pip install', 'npm publish', '--output', '--out-file', '-outfile',
  'start-process', 'set-item', 'add-type', 'reg add', 'schtasks', 'shutdown',
]

const READ_ONLY_COMMAND = /^(?:git\s+(?:status|diff|log|show|branch|remote\s+-v|rev-parse)\b|ls\b|dir\b|Get-ChildItem\b|gci\b|cat\b|type\b|Get-Content\b|gc\b|head\b|tail\b|wc\b|grep\b|rg\b|Select-String\b|where\b|Get-Command\b|which\b|Test-Path\b|Get-Item\b|Get-Location\b|pwd\b|echo\b|Write-Output\b|node\s+--version\b|python\s+--version\b|npm\s+(?:ls|list|--version)\b|pnpm\s+(?:list|ls|--version)\b|\S+\s+--version\b)/i

const DOC_PATH = /\.(?:md|markdown|txt|rst|json|jsonl|ya?ml|toml|ini|cfg|conf|csv|tsv|log)$/i

const states = new Map()

/** Stable short id used in the per-session theory file name. */
export function shortSessionId(sessionId) {
  const id = String(sessionId ?? '')
  const hex = id.match(/([0-9a-fA-F]{8})/)?.[1]
  if (hex) return hex.toLowerCase()
  const sanitized = id.replace(/[^a-zA-Z0-9]/g, '').slice(0, 8)
  return sanitized.length > 0 ? sanitized : 'default'
}

export function theoryPath(root, sessionId) {
  return path.join(root, `THEORY-${shortSessionId(sessionId)}.md`)
}

function stateKey(sessionId) {
  return String(sessionId).replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 128)
}

function stateFile(sessionId) {
  return path.join(STATE_DIR, `${stateKey(sessionId)}.json`)
}

/** Load persisted per-session state; tolerant of missing or corrupt files. */
export function loadState(sessionId) {
  const fresh = { disabled: false, taskStartedAt: 0, codeFiles: [], mutations: 0 }
  try {
    const raw = JSON.parse(fs.readFileSync(stateFile(sessionId), 'utf8'))
    return {
      disabled: raw?.disabled === true,
      taskStartedAt: Number.isFinite(raw?.taskStartedAt) ? raw.taskStartedAt : 0,
      codeFiles: Array.isArray(raw?.codeFiles) ? raw.codeFiles.filter((item) => typeof item === 'string') : [],
      mutations: Number.isFinite(raw?.mutations) ? raw.mutations : 0,
    }
  } catch {
    return fresh
  }
}

function saveState(sessionId, state) {
  try {
    fs.mkdirSync(STATE_DIR, { recursive: true })
    const target = stateFile(sessionId)
    const tmp = `${target}.${process.pid}.tmp`
    fs.writeFileSync(tmp, JSON.stringify({
      disabled: state.disabled === true,
      taskStartedAt: state.taskStartedAt,
      codeFiles: [...state.codeFiles],
      mutations: state.mutations,
    }), 'utf8')
    fs.renameSync(tmp, target)
  } catch {
    // Persistence is best-effort; in-memory state still enforces the gate.
  }
}

function stateOf(sessionId) {
  let state = states.get(sessionId)
  if (state === undefined) {
    const loaded = loadState(sessionId)
    state = {
      disabled: loaded.disabled,
      taskStartedAt: loaded.taskStartedAt,
      codeFiles: new Set(loaded.codeFiles),
      mutations: loaded.mutations,
    }
    states.set(sessionId, state)
  }
  return state
}

function fencedBlocks(text) {
  return (text.match(/```[\s\S]*?```/g) ?? []).filter((block) => block.replace(/```/g, '').trim().length > 0).length
}

function backtickedRefs(text) {
  return (text.match(/`[^`\n]{2,}`/g) ?? []).length
}

/** Check one tier; returns the missing requirements (empty = passes). */
export function inspectTier(text, tier) {
  const spec = TIERS[tier]
  if (spec === undefined) return []
  const body = String(text ?? '')
  const problems = []
  const length = [...body].length
  if (length < spec.minChars) problems.push(`正文 ${length} 字 < ${spec.minChars}`)
  for (const section of spec.sections) {
    if (!new RegExp(`(^|\\n)#{1,3}\\s*[^\\n]*${section}`).test(body)) problems.push(`缺「${section}」小节`)
  }
  const blocks = fencedBlocks(body)
  if (blocks < spec.blocks) problems.push(`代码块 ${blocks} 段 < ${spec.blocks}`)
  const refs = backtickedRefs(body)
  if (refs < spec.refs) problems.push(`具体引用 ${refs} 个 < ${spec.refs}`)
  return problems
}

/** Strongest tier the text satisfies, or undefined. */
export function passingTier(text) {
  for (const tier of ['deep', 'standard', 'light']) {
    if (inspectTier(text, tier).length === 0) return tier
  }
  return undefined
}

function readTheory(root, sessionId) {
  try {
    const file = theoryPath(root, sessionId)
    const stat = fs.statSync(file)
    const text = fs.readFileSync(file, 'utf8')
    return { text, mtimeMs: stat.mtimeMs, file }
  } catch {
    return undefined
  }
}

function tierRank(tier) {
  return tier === 'deep' ? 3 : tier === 'standard' ? 2 : tier === 'light' ? 1 : 0
}

export function escalated(state) {
  return state.codeFiles.size >= 3 || state.mutations >= 8
}

function argumentString(exec, key) {
  const args = exec.arguments ?? {}
  const value = args[key]
  return typeof value === 'string' ? value : ''
}

function targetPath(exec) {
  return argumentString(exec, 'file_path') || argumentString(exec, 'path')
}

/** Writing a theory file is always allowed; only `theory*.md` names are exempt
 * so a wrong name cannot deadlock the gate. */
function isTheoryFile(target) {
  return /^theory.*\.md$/i.test(path.basename(String(target ?? '')))
}

/**
 * Read-only detection is conservative: one single statement, no chaining,
 * redirection, substitution, or write token.
 */
export function isReadOnlyCommand(command) {
  const trimmed = String(command ?? '').trim()
  if (trimmed.length === 0) return false
  if (/[\r\n]/.test(trimmed)) return false
  const lowered = trimmed.toLowerCase()
  for (const token of WRITE_TOKENS) {
    if (lowered.includes(token.toLowerCase())) return false
  }
  return READ_ONLY_COMMAND.test(trimmed)
}

/** Required tier for one prospective mutation. */
export function requiredTierFor(exec, state) {
  if (exec.name === 'write' || exec.name === 'edit') {
    const target = targetPath(exec)
    if (isTheoryFile(target)) return 'none'
    if (DOC_PATH.test(target)) return 'light'
    return escalated(state) ? 'deep' : 'standard'
  }
  if (COMMAND_TOOLS.has(exec.name)) {
    if (isReadOnlyCommand(argumentString(exec, 'command'))) return 'none'
    return escalated(state) ? 'deep' : 'standard'
  }
  return 'standard'
}

function evaluate(root, state, tier, sessionId) {
  const theory = readTheory(root, sessionId)
  if (theory === undefined) {
    return { open: false, problems: [`尚未写本会话理论文件：${theoryPath(root, sessionId)}`] }
  }
  if (theory.mtimeMs < state.taskStartedAt) {
    return { open: false, problems: ['本会话理论文件是旧任务的，需要针对本次指令重写'] }
  }
  const achieved = passingTier(theory.text)
  if (achieved !== undefined && tierRank(achieved) >= tierRank(tier)) {
    return { open: true, problems: [], achieved }
  }
  return { open: false, problems: inspectTier(theory.text, tier), achieved }
}

function tierLabel(tier) {
  return tier === 'none' ? '无需理论' : tier === 'light' ? '轻量理论' : tier === 'standard' ? '标准理论' : '深度理论'
}

function hintFor(tier) {
  if (tier === 'light') return '轻量理论：含「目标」「验证」、≥150 字、≥1 个反引号对象'
  if (tier === 'standard') return '标准理论：五节齐全、≥600 字、1 段可运行代码块、≥3 个具体引用'
  return '深度理论：五节齐全、≥1200 字、2 段代码块、≥5 个具体引用'
}

function policyText(root, state, sessionId) {
  if (state.disabled) return '理论闸门：本会话已由用户关闭。'
  if (root === undefined) return '理论闸门：无法确定工作区，闸门未生效。'
  const theory = readTheory(root, sessionId)
  const achieved = theory === undefined ? undefined : passingTier(theory.text)
  const freshness = theory === undefined
    ? '无理论文件'
    : theory.mtimeMs >= state.taskStartedAt ? '对应最新指令' : '早于最新指令，需要重写'
  return `理论闸门：自适应。${achieved ? `当前理论等级=${tierLabel(achieved)}（${freshness}）` : `当前无合格理论（${freshness}）`}；`
    + `本会话理论文件：${theoryPath(root, sessionId)}；`
    + `本任务已改代码文件 ${state.codeFiles.size} 个、变更 ${state.mutations} 次`
    + `${escalated(state) ? '，下一要求=深度理论' : ''}。`
}

export function apply(ctx) {
  const directories = ctx.get('workingDirectory')

  /** Stable workspace roots, current directory first. */
  function rootsOf(agent) {
    const roots = []
    try {
      if (directories !== undefined) {
        const current = directories.get(agent.session)
        if (typeof current === 'string' && current.length > 0) roots.push(current)
      }
    } catch {
      // fall through
    }
    try {
      const headerCwd = agent.session?.header?.cwd
      if (typeof headerCwd === 'string' && headerCwd.length > 0 && !roots.includes(headerCwd)) roots.push(headerCwd)
    } catch {
      // fall through
    }
    return roots
  }

  /** The root whose per-session theory file decides the gate. */
  function gateRoot(agent) {
    const roots = rootsOf(agent)
    for (const root of roots) {
      if (readTheory(root, agent.session.id) !== undefined) return root
    }
    return roots[0]
  }

  ctx.tools.guard((exec) => {
    try {
      if (!MUTATING_TOOLS.has(exec.name)) return undefined
      const agent = exec.agent
      if (agent === undefined) return undefined
      const sessionId = agent.session.id
      const state = stateOf(sessionId)
      if (state.disabled) return undefined
      const root = gateRoot(agent)
      if (root === undefined) return undefined

      const tier = requiredTierFor(exec, state)
      if (tier === 'none') return undefined

      const verdict = evaluate(root, state, tier, sessionId)
      if (!verdict.open) {
        const shellHint = COMMAND_TOOLS.has(exec.name)
          ? '（写理论要用 write/edit 工具，shell 写不了它）'
          : ''
        return `理论闸门（自适应，工具层强制）：本操作需要「${tierLabel(tier)}」，当前未满足。`
          + `${verdict.problems.length > 0 ? `缺：${verdict.problems.join('；')}。` : ''}`
          + `请更新本会话理论文件后重试${shellHint}；每条新指令重新上锁，要求：${hintFor(tier)}。`
      }

      state.mutations += 1
      if ((exec.name === 'write' || exec.name === 'edit') && !DOC_PATH.test(targetPath(exec))) {
        state.codeFiles.add(path.resolve(root, targetPath(exec)))
      }
      saveState(sessionId, state)
      return undefined
    } catch {
      return undefined
    }
  })

  ctx.effect(() => ctx.systemPrompt.section({
    name: 'theory-gate:policy',
    order: 10150,
    required: true,
    interpolate: false,
    text: (context) => {
      const agent = context?.agent
      if (agent === undefined) return ''
      const sessionId = agent.session.id
      const state = stateOf(sessionId)
      const root = gateRoot(agent)
      return '理论闸门（自适应，工具层强制，非建议）：要求随任务规模自动升降。'
        + '只读命令（单条 `git status`/`ls`/`cat`/`--version` 等，不带管道/分号/重定向/写令牌）不需要理论；'
        + '改文档/数据文件需要「轻量理论」（目标/验证，≥150 字，≥1 个反引号对象）；'
        + '改代码或执行会改状态的命令需要「标准理论」（五节齐全，≥600 字，1 段可运行代码块，≥3 个具体引用）；'
        + '同一任务改 ≥3 个代码文件或 ≥8 次变更后自动升为「深度理论」（≥1200 字，2 段代码块，≥5 个引用）。'
        + '理论文件**按会话隔离**，只能写自己的那份；`theory*.md` 写入永远允许；合格即自动放行，无需用户批准；每条新指令重新上锁。'
        + '委派（subagent/workflow/组队）不受限制，但子会话的写操作同样受闸门约束。'
        + `\n${policyText(root, state, sessionId)}`
    },
  }), 'theory-gate policy section')

  ctx.effect(() => ctx.commands.register({
    name: 'theory',
    description: '查看自适应理论闸门状态与理论文件路径；off/on 可关闭或恢复本会话闸门',
    input: { hint: 'status | check | off | on' },
    handler: ({ agent, rawInput }) => {
      const sessionId = agent?.session?.id
      if (!sessionId) return { kind: 'error', text: '当前会话没有可用的 session id。' }
      const state = stateOf(sessionId)
      const word = String(rawInput ?? '').trim().toLowerCase()
      if (word === 'off') {
        state.disabled = true
        saveState(sessionId, state)
        return { kind: 'success', text: '理论闸门已关闭（仅本会话）；/theory on 可恢复。' }
      }
      if (word === 'on') {
        state.disabled = false
        saveState(sessionId, state)
        return { kind: 'success', text: '理论闸门已恢复。' }
      }
      const root = gateRoot(agent)
      if (root === undefined) return { kind: 'error', text: '无法确定工作区目录。' }
      const file = theoryPath(root, sessionId)
      if (state.disabled) return { kind: 'success', text: `理论闸门：已关闭。本会话理论文件：${file}` }
      const theory = readTheory(root, sessionId)
      const achieved = theory === undefined ? undefined : passingTier(theory.text)
      const nextTier = escalated(state) ? 'deep' : 'standard'
      return {
        kind: 'success',
        text: `理论闸门（自适应）：${achieved ? `当前理论=${tierLabel(achieved)}` : '当前没有合格理论'}\n`
          + `本任务：代码文件 ${state.codeFiles.size} 个、变更 ${state.mutations} 次 → 下一次代码变更需要 ${tierLabel(nextTier)}\n`
          + `本会话理论文件：${file}`,
      }
    },
  }), 'theory-gate command')

  ctx.on('agent/pre-step', async (payload, next) => {
    const decision = await next()
    try {
      const sessionId = payload?.agent?.session?.id
      if (sessionId === undefined) return decision
      const hasUserMessage = Array.isArray(decision?.messages)
        && decision.messages.some((message) => message?.source?.kind === 'user')
      if (hasUserMessage) {
        const state = stateOf(sessionId)
        state.taskStartedAt = Date.now()
        state.codeFiles = new Set()
        state.mutations = 0
        saveState(sessionId, state)
      }
    } catch {
      // Never break a step because of gate bookkeeping.
    }
    return decision
  }, { global: true })
}
