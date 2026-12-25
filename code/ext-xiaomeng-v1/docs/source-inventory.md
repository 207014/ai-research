# Migration Inventory

The new runtime intentionally copies selected source modules as package-owned modules from `C:\AI\xiaomeng成品\实现`.

| Area | Migrated components | Role |
|---|---|---|
| Cognition | `cognitive_contracts`, `environment_adapter`, `cognitive_workspace`, `agent_core` | environment-neutral contract kernel |
| Authorization | `action_gate`, `body_outcome` | real-action authorization and outcome separation |
| DN evidence | `p1_ledger_core`, `p1_ledger_wal` | durable prediction/outcome audit facts |
| DN memory | `dn_memory_consumer`, `dn_memory_governance`, governance journal | future ledger-derived governed memory path |
| Adaptation | `dn_adaptive_core` | bounded hypothesis/probe candidate component |
| Vision/sandbox | visual learner and screen-teaching virtual input/frame modules | deterministic perception/body regression surface |

Not migrated: legacy `main.py`, archived DN versions, direct legacy screen operations, demos, random/synthetic fallback loops, old general memory stores, generated logs/caches, multi-gigabyte knowledge files, model assets, and hard-coded path/service code.

Migration does not imply that any copied candidate component is a verified production capability or 通用智能 evidence.
