# XiaoMeng

XiaoMeng is an evidence-governed multimodal embodied-learning research runtime.

It does not treat an executor acknowledgement, a simulator result, or a model guess as verified knowledge. The runtime binds observation, prediction, action, independent outcome verification, durable ledger evidence, governed memory, and candidate learning into one lifecycle.

## Safety and capability model

- Each organ reports `AVAILABLE`, `DEGRADED`, `UNAVAILABLE`, or `DISABLED`.
- The sound organ learns only raw PCM structure, mel/F0/energy features, and opaque acoustic units. It never decodes sound into text and never synthesizes speech.
- Missing organs contribute no synthetic replacement data.
- The primary teaching body is a dedicated local teaching window. The sandbox is regression-only.
- Local desktop actions are disabled unless explicitly connected with an observed target and an explicit containment policy.
- Every action must pass target containment, ActionGate authorization, and independent before/after verification before it can create learning evidence.
- Candidate learners never mutate an active generation in place.
- Text is an independent observed symbol stream; it is never treated as an automatic rendering of audio.

## Status

This repository is a research runtime foundation. Its DN-Growth components are preserved as candidate/infrastructure contracts until production end-to-end evidence establishes a narrower verified capability.

The project operating laws are recorded in
[`docs/architecture/project-operating-laws.md`](docs/architecture/project-operating-laws.md).
In particular, detached minimum implementations, tool-only experiments, and
unretained training results do not count as progress.

The repository-level handoff rules are recorded in [`AGENTS.md`](AGENTS.md) and
are binding for runtime, sensor, evaluation, and training changes.
