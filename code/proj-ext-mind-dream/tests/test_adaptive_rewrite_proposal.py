"""Birth scheduling remains fair while real histories and old source records survive."""

import copy

import pytest

from mind_seed.core import CoreConfig, SeedCore, _validate_source
from mind_seed.schema import canonical_bytes


def _core():
    return SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))


@pytest.mark.parametrize("bits", [
    [], [0.5, 0.6, 0.7], [0.5 + 0.01 * i for i in range(32)],
    [1.5] * 16,
])
def test_recent_error_diagnostics_do_not_preempt_node_growth(bits):
    core = _core()
    model = core.ensure_experience()
    model["recent_bits"] = list(bits)
    core.search_cursor = 4 * 9  # Structural family 9 is always add_node.
    proposal = core.next_rewrite(None)
    assert proposal.source == "fixed_grammar"
    assert proposal.operations == [{"op": "add_node"}]
    assert core.search_cursor == 4 * 9 + 1
    assert model["recent_bits"] == bits
    assert core.node_count == 2  # Generation does not install growth.


def test_birth_grammar_without_experience_does_not_create_a_model():
    core = _core()
    before = canonical_bytes(core.state_dict())
    proposal = core._grammar_rewrite(0)
    assert proposal.source == "fixed_grammar"
    assert proposal.operations == [{"op": "learning", "field": "exploration", "value": 0.0}]
    assert canonical_bytes(core.state_dict()) == before
    assert "experience_model" not in core.memory


def test_failed_growth_history_does_not_reserve_capacity_priority():
    core = _core()
    model = core.ensure_experience()
    model["recent_bits"] = [0.9] * 16
    prior = core.propose_rewrite([{"op": "add_node"}])
    core.record_growth_result(prior, accepted=False, reason="TRIAL_REVERTED", cost=1)
    before = copy.deepcopy(core.growth_state)
    for cycle in range(2):
        core.search_cursor = 4 * (23 * cycle + 9)
        proposal = core.next_rewrite(None)
        assert proposal.source == "fixed_grammar"
        assert proposal.operations == [{"op": "add_node"}]
    assert core.growth_state == before
    assert model["recent_bits"] == [0.9] * 16


def test_capacity_family_includes_upper_bound_and_excludes_unchanged_values():
    core = _core()
    model = core.ensure_experience()
    model["buffer_size"] = 16
    fields = ("max_views", "max_programs", "max_keys", "max_stream", "buffer_size", "refresh")
    values = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
    expected = [(field, value) for field in fields for value in values if value != model[field]]
    before = canonical_bytes(core.state_dict())
    operations = [core._structured_rewrite(23 * rank + 19).operations[0]
                  for rank in range(len(expected))]
    assert [(operation["field"], operation["value"]) for operation in operations] == expected
    assert all(operation["op"] == "experience" for operation in operations)
    assert {operation["field"] for operation in operations if operation["value"] == 8192} == set(fields)
    assert canonical_bytes(core.state_dict()) == before


def test_fixed_schedule_restores_the_same_next_candidate_and_cursor():
    core = _core()
    core.ensure_experience()["recent_bits"] = [0.9, 0.92, 0.95, 0.98, 1.0]
    core.search_cursor = 4 * (23 + 9)
    restored = SeedCore.from_state_dict(core.state_dict())
    proposal = core.next_rewrite(None)
    assert restored.next_rewrite(None) == proposal
    assert restored.search_cursor == core.search_cursor
    assert core.memory["experience_model"]["recent_bits"] == [0.9, 0.92, 0.95, 0.98, 1.0]


def test_historical_adaptive_source_remains_readable_without_new_adaptive_dispatch():
    assert _validate_source("adaptive_experience") == "adaptive_experience"
    core = _core()
    core.ensure_experience()["recent_bits"] = [0.5 + 0.01 * i for i in range(32)]
    for ordinal in range(23):
        proposal = core._structured_rewrite(ordinal)
        assert proposal is None or proposal.source == "fixed_grammar"
