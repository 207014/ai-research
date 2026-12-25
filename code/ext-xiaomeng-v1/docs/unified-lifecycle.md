# Unified Lifecycle

The runtime has one authority path:

```text
health-gated organ -> canonical event -> causal episode -> ActionGate
-> contained execution -> independent verification -> immutable episode
-> candidate transition learner
```

## Evidence rules

1. A missing or disabled organ creates no replacement sample.
2. Observations, actions, and verification records must share one session and environment and be strictly causally ordered.
3. Executor dispatch is not outcome verification.
4. Only `VERIFIED` episodes are eligible as positive learning evidence. `FAILED` and `INCONCLUSIVE` remain stored as constraints.
5. Repeated success is insufficient to claim a skill: the initial state must vary and there must be at least three independent verified episodes.
6. Candidate learners do not change active behavior in place.

## Digital-neural boundary

The migrated P1 ledger is an append-only, replayable audit substrate. Its present contract intentionally settles external `VERIFIED` outcomes as audit-only/zero-credit facts. The new `P1AuditBridge` preserves that behavior. It is not a production Event v2 verifier or a claim that P1 has absorbed real-world learning.

A future production promotion requires an independently reviewed Event v2 adapter, independent verifier identity and evidence contract, recovery/fault-injection coverage, and governed-memory end-to-end evidence.

## Desktop boundary

The desktop organ is off by default. Enabling it requires a configured containment boundary: allowed process, allowed title, or allowed screen region. It accepts only pointer movement/click, key press, and text entry. It rejects implicit target selection, unsupported action types, rate-limit breaches, capture failure, target mismatch, and repeated verification failures. Any such failure stops the body.
