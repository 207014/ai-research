"""Package B increment 1 cheap gates: one main-loop state step, three distinct
counters (sequence / neural_clock / command_id), one forward per Clock, and the
§2 input physics (level holds, pulse returns to neutral, organ latch untouched).

These are falsifiable seams for the new public state_step / neural_clock, not
capability claims. think now advances the whole graph, which is a dynamics change
from the old think(node0); the gates pin the new semantics.
"""

from dataclasses import replace
from fractions import Fraction

import pytest

from mind_seed.core import CoreConfig, SeedCore
from mind_seed.organ import CharacterOrgan, ToySignalOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import Event


def _graph(seed=5, nodes=4, edges=4):
    core = SeedCore(CoreConfig(initial_nodes=nodes, initial_edges=edges, seed=seed),
                    prediction_channels=("obs.signal",), action_channels=("act.motor",))
    for index, node in enumerate(core.nodes):
        node.state = 0.15 * (index + 1)
    return core


def test_state_step_advances_every_node_and_counts_one_neural_step():
    core = _graph()
    before = [node.state for node in core.nodes]
    clock0 = core.neural_clock
    core.state_step({"obs.signal": 0.5})
    after = [node.state for node in core.nodes]
    assert core.neural_clock == clock0 + 1
    # Every node advanced, not just node 0; previous_state captured the whole graph.
    assert core.previous_state == before
    assert all(new != old for new, old in zip(after, before))
    assert any(new != old for new, old in zip(after[1:], before[1:]))


def test_state_step_recurses_credit_even_with_zero_error():
    core = _graph()
    core.state_step({"obs.signal": 0.5})
    first = core.credit_ref.cid
    core.state_step({"obs.signal": 0.5})
    second = core.credit_ref.cid
    assert first != second  # E keeps recursing; the anchor identity changes


def test_think_pushes_whole_graph_and_neural_clock_not_sequence_or_command(tmp_path):
    runtime = SeedRuntime.local(_graph(), ToySignalOrgan(), budget=1000,
                                checkpoint_dir=tmp_path)
    before = [node.state for node in runtime.core.nodes]
    neural0, sequence0 = runtime.core.neural_clock, runtime.sequence
    runtime.think()
    after = [node.state for node in runtime.core.nodes]
    assert all(new != old for new, old in zip(after, before))
    assert runtime.core.neural_clock == neural0 + 1
    assert runtime.sequence == sequence0 + 1  # event order is its own counter
    assert runtime.core.credit_ref is not None


def test_tick_and_think_each_count_one_neural_step_and_command_is_separate(tmp_path):
    runtime = SeedRuntime.local(SeedCore(), ToySignalOrgan(), budget=1000,
                                goals={"obs.signal": 0.0}, checkpoint_dir=tmp_path)
    neural0 = runtime.core.neural_clock
    runtime.think()
    assert runtime.core.neural_clock == neural0 + 1
    record = runtime.tick()
    assert runtime.core.neural_clock == neural0 + 2  # tick's state step also counts
    assert isinstance(record["command_id"], str) and record["command_id"]
    # command_id identities are external transactions, never the neural counter.
    assert record["command_id"] != str(runtime.core.neural_clock)


def test_sequence_advances_on_receive_without_a_neural_step(tmp_path):
    port = CharacterOrgan()
    runtime = SeedRuntime.local(SeedCore(), port, budget=1000,
                                goals={"read.present": 1.0}, checkpoint_dir=tmp_path)
    neural0, sequence0 = runtime.core.neural_clock, runtime.sequence
    runtime.receive(payload=[65], authority="owner")  # admits input, no state step
    assert runtime.sequence == sequence0 + 1
    assert runtime.core.neural_clock == neural0      # event order is not neural time


def test_one_forward_per_clock_think_then_tick_does_not_reactivate():
    core = _graph(nodes=2, edges=2)
    observations = {"obs.signal": 0.5}
    neural0 = core.neural_clock
    core.state_step(observations)          # think's single full forward
    assert core.neural_clock == neural0 + 1
    states = [node.state for node in core.nodes]
    core.tick(observations, forced_actions={"act.motor": 0.0})  # same-Clock tick
    assert core.neural_clock == neural0 + 1  # selection only, no second _activate
    assert [node.state for node in core.nodes] == states


def test_fresh_tick_still_activates_once():
    core = _graph(nodes=2, edges=2)
    neural0 = core.neural_clock
    core.tick({"obs.signal": 0.5}, forced_actions={"act.motor": 0.0})
    assert core.neural_clock == neural0 + 1


class _PulsePort(ToySignalOrgan):
    """Declares its one observation wire a pulse: active for the event's single
    state step, then back to the declared neutral."""

    def input_semantics(self):
        return {"obs.signal": {"kind": "pulse", "neutral": 0.0}}


def _capture_drive(monkeypatch):
    captured = {}
    original = SeedCore.state_step

    def spy(core, observations, **kwargs):
        captured.clear()
        captured.update(observations)
        return original(core, observations, **kwargs)

    monkeypatch.setattr(SeedCore, "state_step", spy)
    return captured


def test_level_holds_last_real_value_during_internal_think(tmp_path, monkeypatch):
    organ = ToySignalOrgan(signal=0.8, drift=0.0, action_gain=0.0)
    runtime = SeedRuntime.local(SeedCore(), organ, budget=1000,
                                goals={"obs.signal": 0.0}, checkpoint_dir=tmp_path)
    runtime.tick()                       # integrates the real level 0.8
    captured = _capture_drive(monkeypatch)
    runtime.think()
    assert captured["obs.signal"] == 0.8  # level held, not zeroed or re-stimulated


def test_pulse_returns_to_neutral_after_its_one_state_step(tmp_path, monkeypatch):
    organ = _PulsePort(signal=0.8, drift=0.0, action_gain=0.0)
    runtime = SeedRuntime.local(SeedCore(), organ, budget=1000,
                                goals={"obs.signal": 0.0}, checkpoint_dir=tmp_path)
    runtime.tick()                       # the pulse's single event step
    assert runtime.core.last_observations["obs.signal"] == 0.8
    captured = _capture_drive(monkeypatch)
    runtime.think()
    assert captured["obs.signal"] == 0.0  # back to declared neutral


def test_think_does_not_consume_or_modify_the_character_latch(tmp_path, monkeypatch):
    port = CharacterOrgan()
    port.feed(b"AB")
    runtime = SeedRuntime.local(SeedCore(), port, budget=1000,
                                goals={"read.present": 1.0}, checkpoint_dir=tmp_path)
    runtime.tick()                       # consumes A, B stays latched unconsumed
    assert port.read() == b"B"
    cursor0, read0 = port.cursor, port.bytes_read
    captured = _capture_drive(monkeypatch)
    runtime.think()
    assert port.cursor == cursor0 and port.bytes_read == read0
    assert port.read() == b"B"           # latch untouched by internal think
    # The held level is the last integrated real byte (A), not an invented one.
    assert captured["read.present"] == 1.0


def test_presence_distinguishes_byte_zero_from_absent():
    port = CharacterOrgan()
    assert port.observe().payload["read.present"] == -1.0  # absent
    port.feed(bytes([0]))
    payload = port.observe().payload
    assert payload["read.present"] == 1.0                  # byte 0 present
    assert all(payload[f"read.bit.{i}"] == -1.0 for i in range(8))


def test_neural_clock_survives_cold_restore(tmp_path):
    runtime = SeedRuntime.local(SeedCore(), ToySignalOrgan(), budget=1000,
                                checkpoint_dir=tmp_path)
    runtime.think()
    runtime.think()
    neural = runtime.core.neural_clock
    assert neural == 2
    runtime.save_checkpoint()
    restored = SeedRuntime.local(SeedCore(), ToySignalOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.core.neural_clock == neural
    assert restored.state_digest() == runtime.state_digest()


def _trial_runtime(tmp_path, monkeypatch):
    """A runtime with an active cohort. A pool of one is the deterministic first
    generator opportunity; these gates concern the dual Clock, not the draw."""
    core = _graph()
    core.config = replace(core.config, proposal_pool=1)
    runtime = SeedRuntime.local(core, ToySignalOrgan(), budget=1000, checkpoint_dir=tmp_path)
    monkeypatch.setattr(SeedCore, "_predict", lambda self, actions, context=None: {
        channel: 0.0 for channel in self.output_channels})
    runtime.develop(trial_feedbacks=2)
    assert runtime.growth_trial is not None
    return runtime


def test_think_baseline_also_advances_whole_graph(tmp_path, monkeypatch):
    runtime = _trial_runtime(tmp_path, monkeypatch)
    baseline_view = runtime.growth_trial["baseline"]
    neural0 = baseline_view["neural_clock"]
    before = [node["state"] for node in baseline_view["nodes"]]
    runtime.think()
    baseline_view = runtime.growth_trial["baseline"]
    assert baseline_view["neural_clock"] == neural0 + 1
    after = [node["state"] for node in baseline_view["nodes"]]
    assert all(new != old for new, old in zip(after, before))


def test_wait_is_a_full_dual_clock_not_an_event_only_pause(tmp_path, monkeypatch):
    runtime = _trial_runtime(tmp_path, monkeypatch)
    live_before = [node.state for node in runtime.core.nodes]
    baseline_view = runtime.growth_trial["baseline"]
    base_before = [node["state"] for node in baseline_view["nodes"]]
    live_clock, base_clock = runtime.core.neural_clock, baseline_view["neural_clock"]
    sequence = runtime.sequence
    runtime.wait()
    assert runtime.core.neural_clock == live_clock + 1
    assert runtime.sequence == sequence + 1
    assert runtime.core.all_events()[-1]["payload"]["waiting"] is True
    assert all(new != old for new, old in zip(
        [node.state for node in runtime.core.nodes], live_before))
    baseline_view = runtime.growth_trial["baseline"]
    assert baseline_view["neural_clock"] == base_clock + 1
    assert all(new != old for new, old in zip(
        [node["state"] for node in baseline_view["nodes"]], base_before))