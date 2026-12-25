/**
 * Editable deployment system-prompt section.
 *
 * Reads `$DSH_HOME/system-prompt.md` on every prompt assembly and contributes
 * it as a required system-prompt section. Edit the file to change the rules;
 * the next model request uses the new text — no restart, no plugin rebuild, and
 * no reliance on AGENTS.md (which is only user-level context).
 *
 * Order 10160 places it after first-party guidance, the environment sections
 * and the theory gate, and before the deployment persona suffix.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

export const name = 'system-prompt-file'
export const inject = ['systemPrompt']

const DSH_HOME = process.env.DSH_HOME || path.join(os.homedir(), '.dsh')
export const RULES_FILE = path.join(DSH_HOME, 'system-prompt.md')

/** Current rules text, or an empty string when the file is missing/empty. */
export function readRules() {
  try {
    return fs.readFileSync(RULES_FILE, 'utf8').trim()
  } catch {
    return ''
  }
}

export function apply(ctx) {
  ctx.effect(() => ctx.systemPrompt.section({
    name: 'deployment:user-system-prompt',
    order: 10160,
    required: true,
    interpolate: false,
    text: () => readRules(),
  }), 'system-prompt-file section')
}
