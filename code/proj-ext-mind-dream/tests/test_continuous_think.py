"""Continuous in-memory thinking (owner 2026-11-15): one think opportunity runs
many Clocks in memory and commits at segment boundaries. Without a crash it
equals the same number of single thinks byte for byte; every later segment is
debited before it runs, and a crash books the cut segment as clock loss."""

import shutil
from fractions import Fraction

import pytest

from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
from mind_seed.schema import canonical_bytes


def born(path, *, authorize_goal=True, budget=100):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ = ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(core, organ, budget=budget, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=budget))
    if authorize_goal:
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def constant_prediction(monkeypatch, value):
    def offer(core, contract):
        core.search_cursor += 1
        code = [["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, value]]
        code += [["emit", channel, 0] for channel in core.output_channels]
        code += [["halt"]]
        return core.propose_rewrite([{"op": "rule", "name": "prediction", "code": code}],
                                    source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)


def fixed_segments(monkeypatch, size):
    monkeypatch.setattr(SeedRuntime, "_segment_clocks",
                        lambda self, remaining: min(size, remaining))


def state_bytes(runtime):
    return canonical_bytes(runtime._state_view())


@pytest.mark.parametrize("cohort", [False, True])
def test_multi_clock_think_equals_single_thinks(tmp_path, monkeypatch, cohort):
    fixed_segments(monkeypatch, 3)
    single, continuous = born(tmp_path / "single"), born(tmp_path / "continuous")
    if cohort:
        constant_prediction(monkeypatch, 1)
        for runtime in (single, continuous):
            runtime.develop(trial_feedbacks=2)
            assert runtime.cohort_baseline is not None
    before = single.checkpoints._commit_id, continuous.checkpoints._commit_id
    receipts = [single.think() for _ in range(10)]
    receipt = continuous.think(clocks=10)
    assert state_bytes(single) == state_bytes(continuous)
    assert receipt == {**receipts[-1], "clocks": 10}
    # One commit after the first Clock, then ceil(9/3) segments, not ten commits.
    assert single.checkpoints._commit_id - before[0] == 10
    assert continuous.checkpoints._commit_id - before[1] == 1 + 3
    restored = born(tmp_path / "continuous", authorize_goal=False)
    assert restored.restore_latest() is True
    assert state_bytes(restored) == state_bytes(single)
    assert restored.think_segment is None and restored.clock_loss is None


def test_young_daly_segments_without_fixing_a_clock_count(tmp_path):
    runtime = born(tmp_path / "live")
    runtime.think(clocks=40)
    assert runtime.think_segment is None and runtime.sequence > 0
    # Interval from measurements: mu * C / clock_time decides, no constant K.
    commit_total, commits = runtime._commit_seconds
    clock_total, clocks = runtime._clock_seconds
    assert commits >= 1 and clocks == 40 and commit_total > 0 and clock_total > 0
    runtime.failure_interval = 1e-12
    assert runtime._segment_clocks(500) == 1
    runtime.failure_interval = 1e12
    assert runtime._segment_clocks(500) == 500


def _crash_at(monkeypatch, call, copy_to=None, source=None):
    original = SeedRuntime._advance_clock
    calls = []

    def crashing(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == call:
            if copy_to is not None:
                shutil.copytree(source, copy_to)
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)
    monkeypatch.setattr(SeedRuntime, "_advance_clock", crashing)
    return original


def test_crash_inside_a_paid_segment_books_clock_loss(tmp_path, monkeypatch):
    fixed_segments(monkeypatch, 4)
    runtime = born(tmp_path / "live")
    budget, sequence = runtime.remaining_budget, runtime.sequence
    cost = 2 * Fraction(runtime.core.config.tick_cost)
    # Clock 1 commits alone with segment 2 (4 Clocks) paid; crash at its 2nd Clock.
    original = _crash_at(monkeypatch, 3, copy_to=tmp_path / "crashed", source=tmp_path / "live")
    with pytest.raises(KeyboardInterrupt):
        runtime.think(clocks=9)
    booked = {"segments": 1, "clocks": 4, "budget": str(4 * cost)}
    assert runtime.think_segment is None and runtime.clock_loss == booked
    assert runtime.remaining_budget == budget - 5 * cost  # paid, never refunded
    assert runtime.sequence == sequence + 1
    # A hard crash leaves only the durable pre-debited record; restore books it.
    monkeypatch.setattr(SeedRuntime, "_advance_clock", original)
    restored = born(tmp_path / "crashed", authorize_goal=False)
    assert restored.restore_latest() is True
    assert restored.think_segment is None and restored.clock_loss == booked
    assert restored.remaining_budget == budget - 5 * cost
    assert restored.sequence == sequence + 1
    restored.think(clocks=3)
    assert restored.clock_loss == booked and restored.sequence == sequence + 4
    again = born(tmp_path / "crashed", authorize_goal=False)
    assert again.restore_latest() is True and again.clock_loss == booked


def test_insufficient_budget_for_all_clocks_runs_none(tmp_path):
    runtime = born(tmp_path / "live", budget=1)
    digest, sequence = runtime.core.state_digest(), runtime.sequence
    from mind_seed.gate import GateError
    with pytest.raises(GateError, match="insufficient internal compute budget"):
        runtime.think(clocks=10 ** 6)
    assert runtime.core.state_digest() == digest and runtime.sequence == sequence
