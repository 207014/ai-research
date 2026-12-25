"""Scoring obligation NONE/OPEN/SETTLED (protocol §3).

The obligation is fixed by the course's pre-declared scoring contract at action
time, not by whether feedback happens to be absent: evaluation=None does NOT
auto-open a teacher-feedback debt. NONE rejects unauthorized additional scoring.
"""

import pytest

from mind_seed import (BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime,
                      ToySignalOrgan)
from mind_seed.gate import GateError


def born(path=None, goals=None, feedback=False):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ = ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(core, organ, budget=100, goals=goals, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=100))
    if feedback:
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def test_targets_goal_action_owes_no_feedback():
    runtime = born(goals={"obs.signal": 0.0})
    assert runtime.goal.kind == "targets"
    command = runtime.tick()["command_id"]
    record = runtime.records[command]
    # evaluation is absent, yet the pre-declared contract owes no teacher feedback.
    assert record["evaluation"] is None
    assert record["obligation"] == "NONE"
    assert not runtime._is_open(record)
    assert sum(1 for rec in runtime.records.values() if runtime._is_open(rec)) == 0


def test_feedback_goal_opens_then_settles():
    runtime = born(feedback=True)
    command = runtime.tick()["command_id"]
    record = runtime.records[command]
    assert record["obligation"] == "OPEN" and runtime._is_open(record)
    runtime.feedback("eval1", command, 1.0, authority="owner", search=False)
    settled = runtime.records[command]
    assert settled["obligation"] == "SETTLED"
    assert settled["evaluation"] == "eval1"
    assert not runtime._is_open(settled)


def test_none_obligation_rejects_unauthorized_feedback():
    runtime = born(goals={"obs.signal": 0.0})
    command = runtime.tick()["command_id"]
    with pytest.raises(GateError, match="NONE obligation"):
        runtime.feedback("eval1", command, 1.0, authority="owner", search=False)


def test_obligation_survives_cold_restore(tmp_path):
    runtime = born(path=tmp_path, feedback=True)
    command = runtime.tick()["command_id"]
    runtime.save_checkpoint()
    restored = born(path=tmp_path)
    assert restored.restore_latest()
    assert restored.records[command]["obligation"] == "OPEN"
    assert restored._is_open(restored.records[command])


def test_v12_record_without_obligation_derives_from_contract():
    # A pre-contract archive carries no explicit obligation: derive it from the
    # settled state and the bound feedback channel, preserving v12 acceptance.
    open_rec = {"evaluation": None, "goal_channel": "evaluation.abc"}
    none_rec = {"evaluation": None, "goal_channel": None}
    settled_rec = {"evaluation": "e1", "goal_channel": "evaluation.abc"}
    assert SeedRuntime._record_obligation(open_rec) == "OPEN"
    assert SeedRuntime._record_obligation(none_rec) == "NONE"
    assert SeedRuntime._record_obligation(settled_rec) == "SETTLED"


def test_none_records_do_not_exhaust_settlement_capacity():
    # A self-scored course can keep acting: NONE records are not settlement debt,
    # so they never trip the OPEN-only admission gate (protocol §3/§5).
    runtime = born(goals={"obs.signal": 0.0})
    for _ in range(3):
        runtime.tick()
    assert len(runtime.records) == 3
    assert all(rec["obligation"] == "NONE" for rec in runtime.records.values())
    assert sum(1 for rec in runtime.records.values() if runtime._is_open(rec)) == 0