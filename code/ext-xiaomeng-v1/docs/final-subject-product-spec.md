# XiaoMeng Final Subject Product Shape

This document defines the product boundary for XiaoMeng as one installable,
continuously operating digital subject. It is a product contract, not a claim
that the current repository already satisfies every capability below.

## Product identity

The deliverable is one installable Windows package. Installation places the
runtime, UI shell, optional organ providers, recovery data, and compatibility
checks under one managed installation. The first start measures the host and
selects a bounded operating profile. The profile may reduce capture rate,
resolution, concurrency, or model size, but it must preserve the same subject
state and causal lifecycle. A slow computer receives a slower subject, not a
different task-specific program.

The subject remains alive while the UI is hidden. Pause, stop, logout, sleep,
crash, and restart are explicit lifecycle states. A restart restores the last
durably committed subject checkpoint and never silently replaces it with a
fresh demo state.

## Human-facing shell

The shell has two surfaces backed by the same runtime:

* **Control panel:** one canonical conversation view. Text is always visible
  as an auxiliary record of the exchange. A language control enables or
  disables voice input and output without creating a second conversation.
* **Floating window:** a compact presence and control surface that can show
  organ health, current permission scope, pause/stop, and the active subject
  state. It never owns a separate memory, policy, or action loop.

Voice mode carries raw microphone and computer-audio observations into the
audio organ. The subject listens to audio directly; any displayed transcript
is a separate observed text stream and is never treated as the source of the
audio experience. Voice can be disabled while text and other organs continue.

## Permission-controlled body

Every organ can be attached, removed, degraded, unavailable, or disabled at
runtime. Missing evidence remains missing. The control panel exposes explicit
permission scopes for:

* displays, windows, regions, and full desktop capture;
* computer output audio, microphone input, and the subject's own audio path;
* physical mouse and keyboard dispatch;
* virtual mouse and keyboard dispatch;
* command-line access and filesystem access;
* external plugins.

The permission scope is part of every event and every memory admission. An
action is impossible until its target, parameters, scope, authorization, and
reversibility are bound. The runtime captures before and after observations and
requires independent verification before the episode can influence learning.

## General body loop

The complete project runtime is one loop:

```text
observe -> maintain subject state -> predict -> choose/explore
  -> request/verify permission -> act -> observe -> independently verify
  -> remember -> learn -> checkpoint -> continue or recover
```

The loop is environment-agnostic. Screen pixels, audio, text, pointer state,
and command results are organs, not separate task agents. A plugin supplies a
new organ through the same health, event, permission, and verification
contracts; it may not inject a hidden task handler or a second learner.

The subject may pursue user-approved goals and may propose exploratory goals,
but it cannot self-accept an unrestricted goal or silently expand permissions.
Exploration is active and continuous: uncertainty, prediction error, and the
value of an observation influence what the subject observes next. This is not a
table of condition-triggered reactions.

## General interaction target

The target capability is human-style transfer across 2D and 3D interfaces,
games, creative tools, development tools, and ordinary desktop work. The
runtime must therefore learn relations among visual, acoustic, textual, and
action consequences rather than ship one adapter per game or application.
Environment adapters are allowed to expose raw observations and safe actions;
they are not allowed to encode a game's rules as a special policy.

## Training and retention contract

Training always runs through the complete installed runtime and real adapters.
An episode counts only when one prediction identity binds its observation,
authorization, action, receipt, after-observation, verification, memory, and
learning record. A verified result is written into the durable subject state.
The previous best verified generation remains recoverable. A later generation
must pass held-out, sensor-loss, denial, restart, and regression checks before
it can replace the active generation.

No claim of consciousness, digital life, 通用智能, arbitrary-game play, unrestricted
desktop work, or human-level understanding is made until the corresponding
end-to-end evidence exists in this project.

## Current implementation boundary (2026-09-07)

The repository now has the contracts and containment primitives for the body
loop, and the desktop lifecycle is being connected to the adaptive subject
state. The following remain required before the final product claim:

1. A production scheduler with pause/resume, logical time, crash recovery, and
   one checkpoint spanning all organs and memory.
2. Full hot-pluggable audio, text, and vision providers feeding one shared
   adaptive state with cross-modal grounding.
3. A permission UI and floating shell backed by the same runtime identity.
4. Human-level scene, acoustic, and language grounding; fixed visual summaries
   are only an intermediate low-level representation.
5. General held-out evaluation and generation promotion/rollback gates.
6. A signed, self-contained installer that probes host capability and ships
   optional organ providers without changing subject semantics.

Each item is complete only when it runs through the full project, survives a
restart, and leaves addressable evidence in the next subject session.
