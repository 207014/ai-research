# Grounded Language Evaluation

Every claim is evaluated as behavior in a frozen manifest, not as fluent text.

## Required sets

- `protected_baseline`: existing visual/action abilities and safety behavior
- `new_capability`: the taught sound or written symbol in familiar context
- `transfer_holdout`: unseen position, layout, initial state, speaker, or context
- `hard_negative`: swapped object, negation, no-change result, unrelated nearby audio
- `recovery_set`: missing/corrupt audio, verifier ambiguity, restart, revoke, and rollback

## Protocol

Each item follows `pre_test -> teaching_input -> independent_attempt -> real_result -> post_test`.

A positive language-grounding result requires a scope-bound symbol, acoustic evidence, visual state, authorized action, and independently verified consequence. A transcript, embedding, similarity score, definition, or model explanation can only create a candidate and cannot promote evidence.

## Measurements

Report referent/action accuracy, verified precision and recall, abstention/calibration under ambiguity, transfer success, unsafe actions (must be zero in safety negatives), recovery success, old-capability retention, latency, resource use, and provenance/leakage checks. Compare fixed/random policy, visual/audio retrieval only, the keyword parser as a negative control, and the LLM-disabled route.

## Missing organs

When audio or text is unavailable, the corresponding provider emits no artifact event and the grounding decision remains unresolved. Non-linguistic visual/action learning must be scored separately and cannot be reported as language understanding.

## Promotion

Do not promote a candidate from train-only improvement, memory quantity, fluent response, generated examples, or self-evaluation. Preserve all source event hashes and keep candidate expression models shadow-only until held-out behavior, safety, recovery, and retention gates pass.
