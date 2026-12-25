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
10. **Unified-contract law.** Things that represent the same concept must use
    one explicit, shared contract across observation, fitting, prediction,
    authorization, editing, rollback, persistence, and evaluation. Before
    changing a part, map the whole causal chain, identify every producer and
    consumer, and prove that their units, identities, time bases, encodings,
    and failure semantics agree. A locally correct implementation with a
    mismatched counterpart is a defect, not a valid partial solution.
11. **Anti-tunneling law.** A blocked line is never re-entered by changing only
    its parameters. Before an attempt is made, it must declare which line it
    belongs to, the falsifier it would exclude if it fails, and what already
    exists in the project that could be extended instead of newly built; an
    attempt that can name no falsifier is not run, and a new mechanism is not
    built before the existing one has been read and shown to be insufficient.
    When three consecutive attempts on one line change only the corpus, the
    window, the column set, the feature family, or the model form, that line is
    **capped**: the next move must raise the level of the question (from "can
    this be fitted" to "which general mechanism is missing"), and the cap is
    written into the ledger's capped-line register together with the numbers
    that caused it and the condition that would reopen it. A capped line is not
    re-run, and a capped conclusion is not re-derived, unless its reopen
    condition is met and recorded first. This is a stop rule, not a licence to
    drop a line that is merely difficult: the test is whether the attempt can
    exclude a hypothesis, not whether it is easy. Every work session ends by
    answering, in writing, whether the subject's capability actually changed; if
    it did not, the session's output is labelled as evidence discipline,
    engineering contract, or route decision — measuring more strictly is never
    recorded as progress.

## Target clarification (2026-09-25)

The subject is **not** a fixed model with attached perception and action interfaces.
The target is a **digital brain whose neural structure splits, specializes, connects,
recurses, prunes and consolidates driven by its own activity and its real, independently
verified experience**, and which then persists as one continuous subject.

Two levels must not be confused: *connecting modules* is not *growing a brain*. The graph
base for the second level already exists (`Lineage` with `parent/children/replaced_by`;
declared operations `CREATE/CONNECT/COPY/COMPOSE/SPLIT/MERGE/RETIRE/TRANSITION`;
`CANDIDATE → SHADOW → VERIFIED → RETIRED` lifecycle; evidence/version/budget gates;
atomic commit; save/restore with hash and revision reconciliation).

**Measured status of that base (2026-09-25, verified by grep on the working tree):** of the
eight declared operations, the live production path exercises only **CREATE, CONNECT and
RETIRE** (`neural/compute_subgraph.py`, `runtime/production.py`); `SPLIT`, `COMPOSE`,
`MERGE`, `COPY` and `TRANSITION` have **no production caller**. The graph therefore owns the
*syntax* of splitting while the subject's growth strategy has not yet turned splitting into
an experience-driven live mechanism.

**A phenomenon is not a capability.** None of the following may be reported as capability
growth: node count increasing; revision increasing; an operation existing in the API;
multi-candidate forward prediction existing; object encoding existing; a complete checkpoint.
See the ledger §97–§99 (three-route model-level audit) and
`docs/architecture/完成度总览-20260925.md`.

**Prerequisite acknowledged 2026-09-25:** making any of those operations experience-driven
requires a declared criterion for "this structure made the subject choose better" — and that
criterion does not exist anywhere yet (repo-wide measurement: across 145 data roots,
`held_out_verified > 0`, `behavior_change_observed` and `restart_recovered` are all zero;
`ranking_changed_by_dn` records only whether a ranking changed). Deciding what counts as
"better" changes an acceptance criterion, so it is a user decision, not an implementation
detail.

## Current capability boundary

The following status list records what is connected in the complete runtime and
what remains a blocking limit. These are engineering states, not claims of
digital life, consciousness, or 通用智能.

**2026-09-17 real-machine status (measured on `data/live-pilot-13`, a real
window with real input; sandbox roots can never be accepted):**

**Correction, same day, later runs (the current facts; the bullets below keep the
earlier wording and are not historical rewrites):** `data/live-pilot-13` reached
the human-learning gate's `LEARNED` status — 40 independently `VERIFIED`
consequences out of 146 dispatches (103 of the rest were honestly
`ENVIRONMENT_NO_EFFECT`), 4 **accepted** DN growth generations (each +1 node,
+1..2 edges; holdout error on the targeted dimension fell e.g. 646→401 and
156→71), `behavior_improved_on_held_out: True` with an action-distribution
distance of 0.800, 6 delayed revisits, and experience recovered across a
restart. The genesis-graph statement below is therefore no longer the current
state for that root. `task_learning_verified` stays false and no gate moved.

**2026-09-17 text-channel status (measured on `data/text-pilot-5`, a real
external corpus; see the document index's milestone section):** the same subject
runtime reads a real K12 mathematics textbook stream (263 national-curriculum
PDFs, text layer extracted, 13.6M code points, 17,783 statements, per-PDF
sha256 manifest; `external` provenance). Authority acceptance reports
`status: passed`, `provenance_complete: true`, admission 220/220,
`verified_episode_count: 2`, and the human-learning gate at
`insufficient_evidence` / `EXPERIENCE_RETAINED` (`behavior_change_observed:
false`, held-out 0, restart not recovered). The environment's own verifier
judged 105 `FAILED`, 113 `INCONCLUSIVE` and 2 `VERIFIED` (both single-digit
answers, i.e. indistinguishable from chance: the emitted symbols stay nearly
uniform over the 11 candidates). **No learning may be claimed on this channel.**
The blocking mechanism is now identified and is not the verification machinery:
success is a 1-in-11 guess, while `FAILED` and "answer still an incomplete
prefix" carry no credit, so the emission policy has no gradient; and about half
of all dispatches land on prose where no statement is current. The lever is to
let what was read inform what is emitted (recall), not to relax a gate.
One body-contract addition came out of this channel and applies to every body:
`abandon_in_flight(reason)` is **required** (validated fail-closed at mount).
A dispatched action whose transition is never observed inside the effect window
stays honestly `UNKNOWN` with no credit, but its in-flight bookkeeping must be
released — without that, one missed window locks the subject out of every later
dispatch (`data/text-pilot-4`: 194 refusals, 565 idle cycles). A body that
cannot release stops the run with a stable reason instead of spinning.

- The subject now runs the full real loop on a real screen: observe → predict →
  select → dispatch → observe after → **independent verification** → error into
  precision/Drive memory → checkpoint → restart. It is the first time
  action consequences were independently **VERIFIED** on this machine (7 in one
  run; one click changed 16.3% of the pixels), proven by a strictly increasing
  capture sequence in a single stream rather than by a 16 ms-granular clock.
- **Learning has still not landed.** The learning paths (hypothesis repair and
  DN growth) run on the real machine — a repair proposal reached all five real
  evidence groups and was then honestly `REJECTED` because it did not improve
  prediction on support. No candidate has been accepted, the DN graph is still
  the genesis graph, and `behavior_improved_on_held_out` has never been true.
- Still unproven, and not to be claimed: task learning, language, mathematics,
  cross-environment transfer, autonomous exploration, open-ended play, or 通用智能.
  `task_learning_verified` stays false until a complete task-level contract and
  independent held-out evidence exist.
- Known scale/expressiveness limits that bound how much can be learned: the DN
  member's prediction magnitude is ~257× smaller than the observation's, so it
  is excluded from cross-member comparison as out-of-scale (it must first be
  grown into observation units); the DN's forward is still effectively
  low-rank; and the Drive's selection signals have only just regained
  discrimination (unit-comparable disagreement, never-tried before
  tried-without-consequence).
- Operational preconditions for any real run, each of which silently invalidated
  earlier attempts: the target window must be in the foreground, dispatch must
  be paced to the body's declared `max_actions_per_minute` (12) — an attempt
  beyond that limit is still refused by the body itself, but (since 2026-09-16)
  that refusal injects nothing and no longer emergency-stops the body: it is
  recorded as the attempt's fact and the next cycle may dispatch again once the
  rolling minute frees — capture sequences must be available (Pillow-only
  transports cannot reach VERIFIED), and the target identity must be declared
  (`--process/--process-id/--hwnd/--region`; a title is a label, not an
  identity). A real driver fault (an exception inside the injection path) still
  stops the body permanently; a refusal that injected nothing (foreground /
  containment verdict, rolling-minute limit) never does.
  Since 2026-09-17 the foreground precondition is no longer one-shot.  Input is
  still opened only by the body's own containment checks, but a *recoverable
  containment* authorization failure (the target was not the foreground window /
  temporarily unavailable when `start()` authorized) is now recorded with its
  typed class, and the runtime asks the body to re-run **all** checks explicitly
  — at most once per cycle and only when an action needs dispatch — so a run
  that starts with the target in the background dispatches and settles episodes
  once the target returns (real-machine shape reproduced in
  `tests/integration/test_live_input_reauth_recovery.py`).  A real fault, an
  operator revoke, or a fail-closed stopped body is still never re-authorized
  automatically, and no check, threshold or containment rule was loosened.

- `AdaptiveCore` is now the shared adaptive state used by the lifecycle and
  continuous desktop runtime. It remains a bounded candidate-growth and
  prediction component; it is not by itself a complete cognitive state centre
  and cannot establish digital life, continuity, consciousness, or 通用智能.
- `LifecycleCoordinator` now converts a real `DesktopFrame` into a fixed,
  self-researched visual observation containing luminance, spatial signature,
  Gabor orientation energy, corners, and bounded object slots before feeding
  the shared adaptive state. This remains low-level perception; it does not
  yet represent text, affordances, 2D/3D structure, or scene meaning at a
  human level.
- The deterministic Snake adapter and continuous Snake window/controller now
  feed each real before/action/after/verification chain through the shared
  `AdaptiveCore` using an explicit persisted context cursor. This establishes
  neural-core prediction/error/attribution evidence for Snake; it does not yet
  establish that the resulting low-level visual skill transfers to arbitrary
  games or human-level scene understanding.
- Desktop and production Snake each retain a causal lifecycle, while the
  cross-environment ledger boundary is still being consolidated. Environment
  labels remain necessary, but they must not create a second subject identity.
- Governed memory now synchronizes from the shared P1 ledger, selects only
  admitted `SETTLED_SIM` experience, and feeds the result into the lifecycle
  drive. Real desktop experience remains `audit_only` until a separate real-
  world admission and independent-verification protocol exists.
- `VerifiedTransitionLearner` records episode statistics and candidates but
  does not update the active subject's predictive state or action behavior.
- Evaluation and candidate shadow/canary/rollback infrastructure exists, but
  semantic world-state verification, broad holdouts, hard negatives, safety,
  recovery, regression gates, and durable production promotion are incomplete.
- The lifecycle has a persisted subject checkpoint, recovery path, pause and
  resume controls, and a runtime logical clock. Cross-runtime clock and
  long-duration recovery evidence are still incomplete.
- Audio, text, and vision now have shared event and adaptive-state paths, and
  the registry supports hot-plug, revoke, disable, degrade, and resource
  release. Full production attachment of every provider and cross-modal
  grounding/transfer are still incomplete.
- The shared organ registry persists organ health and permission state and now
  governs production Snake vision, input, and configured audio providers. The
  command-line, filesystem, plugin, multi-display, window, and region
  providers are not all connected to that same lifecycle yet; an unavailable
  slot is not a working sense or actuator.
- The visible and declared external-window providers now discover physical DXGI outputs,
  converts a wholly contained window region into that output's local pixel
  space, and captures a cross-output window through the real virtual-desktop
  fallback. This does not yet mean arbitrary desktop display selection,
  display hot-plug orchestration, per-monitor action-coordinate mapping, or
  complete multi-display control is connected to the shared lifecycle.
- Desktop observation, action, outcome, and verification metadata now enter a
  durable hash-chained canonical event store with permission scopes. The
  desktop lifecycle still retains frame digests and low-level state rather
  than a complete replayable pixel artifact, so visual evidence cannot yet be
  fully reconstructed from the event chain.
- The current visual path intentionally uses bounded fixed-dimension features
  and retains the native frame for evidence; it is not yet human-level scene
  understanding or unrestricted screen control.
- The project cannot currently claim arbitrary-game play, unrestricted desktop
  work, drawing, coding, software development, open-world exploration, or
  long-term subject continuity.

## Required evidence before calling a capability complete

The capability must execute in the full project runtime, with real sensor and
actuator adapters, one causal prediction/action/outcome identity, independent
verification, durable subject-state persistence, restart recovery, and a
held-out evaluation showing that verified experience changes later prediction
and behavior. The retained state must be addressable from the next run and the
previous best verified generation must remain recoverable. Cross-modal and
real-world claims additionally require explicit permission scope, organ
attach/revoke evidence, source provenance, cross-environment holdouts, and
replayable artifacts; simulation evidence cannot be relabeled as real-world
learning credit.
