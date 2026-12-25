> **历史档案 · 非现行入口。** 旧接线说明，供追溯提案与座位信用，不是现行部署或验证清单。 唯一现行入口：[README.md](../README.md)。

# Seat-level Proposal Integration Guide

## Phase 2 Deliverables (Agent-Proposal, 2026-11-16)

**Status**: ✅ Core implementation complete, ready for integration

### What was delivered

1. **`seed/growth_policy.py`** (~150 lines):
   - `propose_rewrite_seat_level(core, seat_registry, family_rotation_index=0)`
   - `extract_position_from_proposal(proposal)` — maps proposal back to seat position
   - Helper functions: `_enumerate_candidates()`, `_position_to_operation()`

2. **`tests/test_growth_policy_seat.py`** (~350 lines):
   - 18 tests covering enumeration, conversion, sampling distribution
   - Key validation: 10.0 weight vs 0.01 weight → ~49% vs 0.1% (500× improvement)

3. **`seed/seat_mock.py`** (fixed bug):
   - MockSeatRegistry.sample_position_by_weight now preserves pre-set weights

### API Contract

```python
# Proposal generation (this module)
from seed import growth_policy

proposal = growth_policy.propose_rewrite_seat_level(
    core=core,
    seat_registry=seat_registry,  # From Agent-Seat
    family_rotation_index=step_count  # Deterministic family rotation
)

# After trial, extract position for seat update
position = growth_policy.extract_position_from_proposal(proposal)

# Seat update (Agent-Credit or main session)
seat_registry.update_seat_after_trial(
    position=position,
    accepted=trial_accepted,
    delta=objective_delta,
    credit=rtrl_credit,
    r_eff=effective_rank,
    error=prediction_error
)
```

### Integration Points (for main session)

#### 1. Runtime develop cycle

Current (family-level):
```python
# seed/runtime.py or scripts/teach.py
proposal = core.next_rewrite()  # Family-level uniform sampling
```

Seat-level option:
```python
# Add CLI flag: --proposal-strategy=seat|family
if args.proposal_strategy == "seat":
    proposal = growth_policy.propose_rewrite_seat_level(
        core, seat_registry, family_rotation_index=step_count
    )
else:
    proposal = core.next_rewrite()  # Preserve family-level for control
```

#### 2. Seat update after trial

After `core.apply_rewrite(proposal)` and trial:
```python
if args.proposal_strategy == "seat":
    position = growth_policy.extract_position_from_proposal(proposal)
    seat_registry.update_seat_after_trial(
        position=position,
        accepted=trial_accepted,
        delta=metrics_after["loss"] - metrics_before["loss"],
        credit=extract_rtrl_credit(core, position),  # Agent-Credit
        r_eff=compute_effective_rank(core),
        error=metrics_after["loss"]
    )
```

#### 3. CLI switch (teach.py or train_*.py)

```python
parser.add_argument(
    "--proposal-strategy",
    choices=["family", "seat"],
    default="family",
    help="Proposal strategy: family-level (uniform) or seat-level (weighted)"
)
```

### Dependencies

- **Agent-Seat** (Day 3): Real `SeatRegistry` implementation
  - Current: `seed.seat_mock.MockSeatRegistry` (functional, tested)
  - Future: `seed.seat.SeatRegistry` with full statistics, pruning, persistence

- **Agent-Credit** (Day 3): RTRL credit extraction
  - API: `extract_rtrl_credit(core, position) -> float`
  - Input: position tuple `(from_node, to_node, "edge")` etc.
  - Output: L2 norm of eligibility trace for that parameter

### Testing

```bash
# Unit tests (all passing)
pytest tests/test_growth_policy_seat.py -v

# Integration test (main session to implement)
python scripts/teach.py \
    --proposal-strategy=seat \
    --task=parity \
    --steps=100
```

### Control Experiment (for Phase 4)

```python
# A0: Family-level baseline (current)
--proposal-strategy=family --window=2

# B: Seat-level (new)
--proposal-strategy=seat --window=8

# Expected: B >> A0 in parity accuracy (theory: 500× better signal separation)
```

### Notes for Main Session

1. **Preserve old proposal function**: `core.next_rewrite()` must remain callable for control experiments
2. **Seat registry lifecycle**: Create once per run, pass to propose/update
3. **Position extraction**: Call `extract_position_from_proposal()` before seat update
4. **Family rotation**: Pass `step_count % 4` as `family_rotation_index` for deterministic rotation

### Red Line Check (AGENTS.md compliance)

✅ **Proposal generation in seed**: `seed/growth_policy.py` (not external orchestration)
✅ **Seat weights are seed parameters**: Updated by seed's own learning law
✅ **Preserved old function**: `core.next_rewrite()` unchanged (control experiments)
✅ **Unique implementation**: No `growth_policy_v2` (direct addition to existing file)

---

**Phase 2 Status**: ✅ Complete and tested with Mock API
**Ready for**: Day 3 integration with real Seat + Credit APIs
**Blocked on**: Main session develop-cycle refactor + CLI flag
