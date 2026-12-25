"""Real feedback persists; birth fairness and program-owned proposal inputs stay distinct."""

from mind_seed.core import CoreConfig, SeedCore, _proposal_literal_program
from mind_seed.gate import GoalSpec
from mind_seed.organ import ToySignalOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import canonical_bytes


def _runtime():
    runtime = SeedRuntime.local(
        SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0, seed=99)),
        ToySignalOrgan(drift=0, action_gain=0), budget=2000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.core.ensure_experience()
    return runtime


def test_real_feedback_changes_learning_without_preempting_fixed_node_family():
    experienced, newborn = _runtime(), _runtime()
    result_channel = experienced.goal.result_channel
    before_bias = experienced.core.prediction_bias[result_channel]
    command = experienced.tick(learn=True)["command_id"]
    experienced.feedback("actual.feedback", command, 1, authority="owner", search=False)
    assert experienced.core.prediction_bias[result_channel] > before_bias
    assert experienced.core.ensure_experience()["updates"] > newborn.core.ensure_experience()["updates"]
    assert experienced.core.ensure_experience()["recent_bits"]
    assert not newborn.core.ensure_experience()["recent_bits"]
    assert "actual.feedback" in experienced.evaluations
    context = experienced._rewrite_context()
    assert context is not None and context.entry == "feedback"
    assert newborn._rewrite_context() is None

    for runtime in (experienced, newborn):
        runtime.core.search_cursor = 4 * 9
        nodes = runtime.core.node_count
        before = canonical_bytes(runtime.core.state_dict())
        restored = SeedCore.from_state_dict(runtime.core.state_dict())
        proposal = runtime.core.next_rewrite(runtime._rewrite_context())
        assert proposal.source == "fixed_grammar"
        assert proposal.operations == [{"op": "add_node"}]
        assert restored.next_rewrite(runtime._rewrite_context()) == proposal
        assert runtime.core.search_cursor == 4 * 9 + 1
        assert runtime.core.node_count == nodes
        assert canonical_bytes(runtime.core.state_dict()) != before  # Cursor advanced.


def _attempts_proposal_program():
    """An explicit fixture program reads real growth history; it is not a learned skill."""
    operations = [{"op": "memory", "key": "scratch", "value": 0}]
    raw = canonical_bytes(operations)
    value_position = raw.index(b'"value":0') + len(b'"value":')
    code = _proposal_literal_program(operations)
    # Keep literal JSON framing, replacing only its one digit with 48+attempts.
    code[2 * value_position:2 * value_position + 1] = [
        ["input", 0, "growth.attempts"], ["const", 1, 48], ["add", 0, 0, 1]]
    return code


def test_program_proposal_can_depend_on_real_completed_trial_and_restore():
    runtime = _runtime()
    before = runtime.core.clone()
    runtime.core.search_cursor = 4 * 9
    assert runtime.develop(trial_feedbacks=1)["status"] == "TRIAL_STARTED"
    command = runtime.tick(learn=True)["command_id"]
    result = runtime.feedback("trial.feedback", command, 0, authority="owner", search=False)["rewrite"]
    assert result["status"] in ("TRIAL_RETAINED", "TRIAL_REVERTED")
    assert runtime.growth_trial is None
    assert before.growth_inputs()["growth.attempts"] == 0
    assert runtime.core.growth_inputs()["growth.attempts"] == 1
    assert "trial.feedback" in runtime.evaluations

    code = _attempts_proposal_program()
    for live_core, expected_attempts in ((before, 0), (runtime.core, 1)):
        # Install the same supplied fixture in isolated candidates using the real API.
        candidate = live_core.rewrite_candidate(live_core.propose_rewrite([
            {"op": "rule", "name": "proposal", "code": code}]))
        candidate.search_cursor = 0
        restored = SeedCore.from_state_dict(candidate.state_dict())
        proposal = candidate.next_rewrite(None)
        assert proposal.source == "proposal_rule"
        assert proposal.operations == [{"op": "memory", "key": "scratch", "value": expected_attempts}]
        assert restored.next_rewrite(None) == proposal
        assert "scratch" not in candidate.memory
        assert "scratch" not in live_core.memory
