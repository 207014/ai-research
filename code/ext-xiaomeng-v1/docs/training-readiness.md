# Training Readiness and Capability Boundary

**Last updated:** 2026-09-07  
**Status:** Complete production Snake runtime and recovery chain are connected and verified; autonomous policy promotion remains blocked until sufficient complete continuous training data and held-out evidence exist. No general capability is ready to claim or promote.

## Executive Summary

The repository contains the following bounded infrastructure. These items are
not evidence of a complete digital subject or 通用智能 capability:

* Stable action aggregation – transition learner groups by `action_key`.
* Multimodal provider contracts – audio, text, and vision providers expose
  health and event interfaces.
* Contained desktop adapter – policy checks, target checks, rate limits, stop,
  and frame-delta verification hooks.
* P1 audit bridge – verified episodes can be recorded with external-source
  scope.
* Frozen evaluation manifests and a protocol runner – manifest and execution
  scaffolding exists, but semantic verification and promotion gates are not
  complete.
* Candidate registry – lineage and rollback data structures exist.
* Snake environment – deterministic engine, renderer, verifier, adapter, and
  teaching-window components exist as separate paths.

**Known gaps in the current infrastructure:**

1. **Semantic outcome verification** – Current verifier checks pixel delta or dict equality; domain-aware criteria are missing.
2. **Raw-acoustic grounding** – Audio provider has PCM/features/opaque units; direct grounding to visual states and verified actions is missing.
3. **Text-audio grounding** – Written symbol learning and bidirectional alignment are missing.
4. **Recovery orchestration** – P1/WAL/governance have primitives but no runtime restart/revoke coordinator.
5. **Production curriculum manifests** – Example sets exist; frozen real-world evaluation cases are missing.

## Current boundary

- Package-isolated runtime with explicit dependencies.
- Canonical event and immutable episode persistence primitives.
- Per-organ health states and no synthetic sensor fallback in the existing
  contracts.
- ActionGate and contained desktop execution primitives.
- Candidate and audit persistence primitives.

The following capabilities are currently blocked and must not be claimed:

- `AdaptiveCore` is not yet the runtime state centre.
- Real desktop frames are not converted into `ObservationFrame.values` and do
  not update adaptive state or future predictions.
- Snake paths are separate from `AdaptiveCore`.
- There is no single authoritative prediction/action/outcome lifecycle.
- Governed memory is not selected and fed into future hypotheses or actions.
- Transition learning does not yet alter future prediction or behavior.
- Evaluation comparison, independent semantic verification, holdouts, hard
  negatives, safety, recovery, and regression promotion gates are incomplete.
- No durable continuous scheduler, logical clock, pause/resume protocol,
  crash recovery, or subject-state checkpoint is connected end to end.
- Audio, text, and vision are not one hot-pluggable sensory system with shared
  adaptive state and cross-modal grounding.
- The current visual representation is a fixed signature, not human-level
  scene understanding or unrestricted screen control.
- Arbitrary-game play, unrestricted desktop work, drawing, coding, software
  development, open-world exploration, consciousness, 通用智能, and long-term
  subject continuity are not established.

## Work allowed now

1. Use the dedicated local teaching application/window as the primary body;
   the sandbox is regression-only.
2. Bind the actual foreground target by observed process/title and optional
   region before any action.
3. Record repeated raw-acoustic, visual, pointer, action, and independently
   verified outcome evidence.
4. Train only from immutable episode snapshots split by environment, layout,
   and source.
5. Evaluate unseen layouts, changed initial state, action denial, sensor loss,
   no-change outcomes, restart recovery, and protected regression before any
   candidate promotion.
6. Keep sound as raw acoustic structure; text, when present, is a separate
   observed symbol stream and never an automatic decoding of sound.

## Not ready to claim or run

- Unrestricted desktop exploration.
- Training directly from arbitrary web/desktop activity.
- Online mutation of an active model or policy.
- P1/governed-memory promotion to production real-world learning credit.
- General intelligence, consciousness, long-term subject continuity, or open-world learning.

## Evidence required before promotion

- A reviewed production Event v2 and independent verifier contract for real-world
  facts.
- Durable governed-memory admission with restart, revocation, and permission
  tests.
- A candidate generation registry with real shadow evaluation, canary
  activation, rollback, and lineage manifests.
- A purpose-built teaching surface and held-out task/layout evaluation set.
- End-to-end subject scheduling, checkpointing, restart recovery, and one
  causal prediction/action/outcome identity.
- Evidence that verified experience changes later prediction and behavior while
  preserving the previous best verified generation.
