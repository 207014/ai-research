# Cleanup Record 2026-09-07

Removed generated continuous screen recordings and failed/empty run outputs from `data/`.

Removed:

- All generated `frames/` directories and `.npy` frame recordings.
- Empty/observation-only runs that had no episodes or candidate artifacts.
- Pytest temporary verification directories and caches.

Preserved:

- Source code under `src/`.
- Tests and configuration.
- Episode and manual-episode JSON manifests.
- P1/WAL/checkpoint/trust-anchor and governance records where present.
- Candidate and evaluation metadata.
- The donor project `C:\\AI\\xiaomeng成品`.
- Model assets, training materials, and user-authored files.

Runtime policy after cleanup:

- Continuous observation remains in bounded memory/GPU buffers.
- It is not persisted as a screen recording.
- Only compact observation metadata and critical action before/after evidence may be persisted.
- No generated frame artifact is valid training evidence unless its dimensions, hash, source window, and provenance are verified.
