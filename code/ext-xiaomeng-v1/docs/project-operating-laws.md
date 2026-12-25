# Project Operating Laws

This project is built toward one persistent, general subject whose reference is
the human being. These laws govern implementation, training, evaluation, and
retention of learned capability.

## Non-negotiable laws

1. **Complete-project law.** No minimum implementation, toy loop, detached
   demo, or tool-first substitute counts as progress. Any implementation must
   run through the actual `xiaomeng` runtime and leave a retained capability in
   the project.
2. **Subject-continuity law.** The subject is a continuously operating loop of
   sensing, state, prediction, exploration, action, verification, memory,
   learning, and recovery. A condition-triggered helper or a finite one-shot
   script is not the subject loop.
3. **Human-reference law.** The reference for generality is how a person can
   observe, act, learn, transfer, and work across environments. Existing AI
   product patterns are not the design target.
4. **No-unapproved-specialization law.** Do not add a task-, game-, device-,
   or domain-specific path unless it is required by the general subject and the
   user explicitly approves the specialization first.
5. **Hot-pluggable-senses law.** Every sense is an independently available,
   degraded, unavailable, or disabled organ that can be attached or removed at
   runtime without replacing missing evidence or resetting the subject state.
6. **Exploration-and-observation law.** Learning comes from continuous
   observation and active exploration. It must not be reduced to a collection
   of condition triggers, scripted labels, or predeclared task handlers.
7. **Retention law.** A successful training result is kept only when the full
   project verifies it, but once kept it remains part of the subject's durable
   state. Later training may extend it or be rejected/rolled back; it may not
   silently discard an earlier verified capability.
8. **Evidence law.** Dispatch, prediction, memory selection, and candidate
   status are not learning by themselves. A single causally bound chain from
   observation through independent verification is required.
9. **Boundary-first law.** Before implementing a capability, record what the
   current project cannot do and the evidence that would make it allowed. Do
   not claim a capability while any required link remains disconnected.

## Current capabilities that must not be claimed

The following are explicit non-capabilities of the current tree. They are
blocking facts, not permanent theoretical limits.

- `AdaptiveCore` is a bounded candidate-growth component. It is not yet the
  runtime state centre and cannot by itself establish digital life, continuity,
  consciousness, or 通用智能.
- `LifecycleCoordinator` now converts a real `DesktopFrame` into low-level
  luminance statistics and feeds them to the shared adaptive state. This is
  only a coarse signal; it does not yet represent objects, spatial relations,
  text, motion, affordances, 2D/3D structure, or scene meaning.
- The deterministic Snake adapter and the continuous Snake window/controller
  are separate paths and neither is connected to `AdaptiveCore`.
- The desktop lifecycle issues a placeholder prediction and `P1AuditBridge`
  issues another prediction, so one action does not yet have one authoritative
  prediction lifecycle.
- Governed memory is implemented as storage and policy infrastructure, but the
  lifecycle does not synchronize, select, or feed it into hypothesis and action
  decisions.
- `VerifiedTransitionLearner` records episode statistics and candidates but
  does not update the active subject's predictive state or action behavior.
- Evaluation pre/post conditions and outcome comparison are placeholders; they
  do not provide general semantic or independent world-state verification.
- Candidate promotion does not enforce real holdout, hard-negative, safety,
  recovery, and regression gates, and the production pointer is not durable.
- There is no continuous subject scheduler with a persisted logical clock,
  pause/resume protocol, crash recovery, or durable subject-state checkpoint.
- Audio, text, and vision are not a hot-pluggable organ system feeding one
  shared adaptive state. Cross-modal grounding and transfer are incomplete.
- The shared organ registry now persists organ health and permission state and
  gates controlled desktop observation and dispatch. Audio, command-line,
  filesystem, plugin, multi-display, window, and region providers are not all
  connected to that same lifecycle yet; an unavailable slot is not a working
  sense or actuator.
- Desktop observation, action, outcome, and verification metadata now enter a
  durable hash-chained canonical event store with their permission scopes.
  The desktop lifecycle currently retains frame digests and low-level state,
  but it does not yet retain the complete captured pixel artifact, so the
  visual evidence cannot yet be fully replayed from the desktop event chain.
- The current visual path intentionally compresses frames to fixed signatures;
  it is not yet human-level scene understanding or unrestricted screen control.
- The project cannot currently claim arbitrary-game play, unrestricted desktop
  work, drawing, coding, software development, open-world exploration, or
  long-term subject continuity.

## Required evidence before calling a capability complete

The capability must execute in the full project runtime, with real sensor and
actuator adapters, one causal prediction/action/outcome identity, independent
verification, durable subject-state persistence, restart recovery, and a
held-out evaluation showing that verified experience changes later prediction
and behavior. The retained state must be addressable from the next run and the
previous best verified generation must remain recoverable.
