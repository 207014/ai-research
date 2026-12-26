[中文](README.md) ｜ **English**

# ai-research — Independent Research on Learning Systems (Weight Reverse-Engineering / Weight Programming / Computational Experiments / Agent Tooling)

A collection of research records and code from an **independent, from-scratch effort to build learning systems**, organized as a "reconstructable knowledge base": one card per project (Markdown with YAML frontmatter), typed edges between cards, and `code/` holding the corresponding implementations and evidence files. **Negative results and falsified conclusions are kept verbatim** — overturned claims are explicitly marked as overturned, never deleted, never polished.

> The knowledge-base framework itself (tooling contract, methodology docs, general engineering notes) lives in the sister repo **kb-framework**. `tools/kb.py`, `SCHEMA.md`, and `_templates/` here share the same origin.

## Research Threads

| Thread | Representative cards | What it is |
|---|---|---|
| **Weight reverse-engineering & programming (Ψ-lang)** | `proj-ext-weight-research` | Reading neural-network weights as code: tensor attribution, circuit extraction, a zero-training composition algebra, capability-transfer experiments from a 35B model to small models. 983 files under `code/proj-ext-weight-research/` |
| **Minimal-system controlled experiments** | `proj-ext-qiongju` | Five independently built minimal learning agents judged against the same nine criteria — all failed; 16 measured lessons (13 adaptive step-size rules rejected, a silent DML gradient bias, etc.). Includes 4 self-trained small checkpoints (~19 MB total) |
| **Continuous-thought digital life** | `proj-ext-research` / `proj-ext-research2` / `proj-ext-test` | The LifeModel document library (notes 00–67) plus an independent verification branch; extensive falsification lists |
| **Cell-seed life** | `proj-ext-mind-dream` | A continuous cell-seed life: single entry point, red-line contract, a 10,639-tick reconciliation, full source and receipts |
| **Brain-inspired runtimes** | `proj-ext-xiaomeng2` / `proj-ext-xiaomeng-new` / `proj-ext-xiaomeng-product` | Fruit-fly mushroom-body priors, evidence governance, the DN-Growth design notes; honest conclusions such as "a layered linear fitter, not a function learner" |
| **A candidate substrate for native organisms** | `proj-ext-hem` | The chimeric CNO Runtime: a minimal "recovers by itself after a hard kill" implementation; B0 independently re-verified 18/18 |
| **Local learning** | `proj-ext-local-error` / `proj-ws-continuous-field` / `proj-ws-neuron-lab` | Local error fields, a continuous negentropy field, vector-cell populations: training experiments and acceptance scripts |
| **Dynamics & emergence** | `proj-ext-negentropy` / `proj-ext-emergence` / `proj-ext-alife` | Single-field fixed-step dynamics; cell clusters from five primitive rules |
| **Bayesian brain (Brain3)** | `proj-ext-bayesian-brain` / `proj-ws-brain3-research` | A single-checkpoint continuous thought timeline; negative results on three classes of overestimated evaluations |
| **Agent tooling & governance** | `proj-ws-dsh-plugins` / `proj-ws-cni-prompt-kit` / `proj-ext-scratch-cni` | Theory-gate, context-panel and team-room plugins; the CNI-X contract-frozen prompt kit |
| **Corpus tooling** | `proj-ext-corpus` / `proj-ext-language-corpus` / `proj-ws-zh-corpus` | The corpus pipeline (filter → dedup → distill → accept) and per-sample generation; raw corpora stay out of the repo |
| **Local inference engineering** | `proj-ext-local-ai` / `proj-ext-bendi-ai` / `proj-ext-mimo-mxfp4-vulkan` | Reverse probes and patches for a local model store, a local dev-assistant shell, a Vulkan MoE paging executor |
| **Self-trained weights & corpus samples** | `assets/` | `xiaomeng-lm_ckpt_best.pt` (19 MB self-trained checkpoint), `sm_arith.jsonl` (long-form arithmetic chains), `m1_full_v2.jsonl` (instruction–response samples) |

## Quick Start

```bash
# Python 3.10+, zero third-party dependencies
python tools/kb.py build          # rebuild index.json / graph.json / INDEX.md
python tools/kb.py validate       # hard checks (broken edges / missing evidence / contract violations)
python tools/kb.py search --query "update rule" --json
python tools/kb.py show --id proj-ext-weight-research --json
python tools/kb.py trace --id exp-ext-qiongju-stepsize-lessons --json
```

Without Python, read `INDEX.md` and `graph.json` directly. Agent onboarding order: `AGENTS.md` → `SCHEMA.md` → cards.

## Publication Scope (Important)

- **The reverse-engineering target is a third-party model's weights; this repo contains no third-party weight files.** All `.pt` / `.json` readings under `code/` are either self-trained small models or small parameter excerpts and measurements obtained by reverse analysis.
- Bulky raw materials (pretraining corpora, full checkpoints, conversation logs, vocabulary files) are **not in this repo**; they remain in the private library. Cards honestly record their size, hashes, and regeneration procedures. References marked "not published with this repo" refer to these.
- The full run-evidence tree of `proj-ext-hem` (`work/`, ~7,400 files) stays private; this repo keeps the code, docs, receipts, and the independent re-verification report.
- This repo is a **public subset** of the original knowledge base: edges pointing to unpublished cards were pruned and are marked "(unpublished project card)" in card bodies. Some engineering-experience cards live in the kb-framework repo.
- Every conclusion is classified as either "measured (logs/receipts on disk)" or "documented claim"; check a card's evidence level and boundary conditions before citing it.
- Texts were sanitized before publication (usernames / LAN addresses / cloud endpoints). Historical ledgers under `code/` (e.g. the dn-growth document-hash list) record **original-file** fingerprints; the measured SHA256 of published copies is authoritative via each card's `salvaged_code.source_sha256` and the rebuilt `_MANIFEST-sha256.tsv`.

## License

- Code (`tools/`, `code/`): MIT (see `LICENSE`)
- Docs & cards (Markdown, corpus samples): CC BY 4.0 (see `LICENSE-docs`)
- `assets/xiaomeng-lm_ckpt_best.pt` is a self-trained checkpoint, released under MIT along with the code.
