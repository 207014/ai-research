# XiaoMeng Engineering Laws

These rules are binding for every change in this repository. The reference
system is a human subject: a persistent body that senses, predicts, explores,
acts, verifies, remembers, learns, and recovers across environments.

## Non-negotiable

- Work directly in the complete `xiaomeng` project runtime. A minimum
  implementation, toy loop, detached demo, or tool-only experiment is not
  project progress.
- A training result counts only when the full project runs it, verifies it,
  and retains the resulting capability in the durable subject state. Later
  training must preserve or explicitly roll back to the previous verified
  capability; it may not silently regress.
- Do not add task-, game-, device-, or domain-specific behavior without the
  user's explicit approval. General subject machinery comes first.
- All senses are hot-pluggable. Each sense can be attached, removed, degraded,
  unavailable, or disabled at runtime without synthetic replacement evidence
  or resetting the subject.
- The subject must continuously observe and explore. Do not replace it with
  condition triggers, scripted handlers, one-shot jobs, or a growing toolbox.
- Before implementing a capability, document what the current project cannot
  do and the evidence required to make that capability complete. Do not claim
  digital life, consciousness, 通用智能, arbitrary-game play, unrestricted desktop
  work, drawing, coding, or long-term continuity before the complete runtime
  proves the required links.

## Required change discipline

1. Read `docs/architecture/project-operating-laws.md` before changing runtime,
   training, evaluation, or sensor code.
2. Keep one causal identity from observation through prediction, authorization,
   action, outcome, independent verification, memory, and learning.
3. Run validation through the real project entrypoint and real adapters. Do not
   use a parallel miniature implementation as evidence.
4. Preserve durable state and a recoverable previous-best generation whenever
   training changes behavior.

