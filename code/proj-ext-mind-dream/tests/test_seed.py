"""Bounded seed learning, gate, growth, and recovery checks."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from mind_seed.checkpoint import CheckpointError, CheckpointStore
from mind_seed.core import CoreConfig, SeedCore
from mind_seed.gate import ActionProposal, GateError, SafetyGate
from mind_seed.organ import CapabilitySpec, ToySignalOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import canonical_bytes


ROOT = Path(__file__).resolve().parents[1]


def _fit(core: SeedCore, gain: float, *, seed: int = 810, steps: int = 1400) -> None:
    samples = random.Random(seed)
    for _ in range(steps):
        observed = samples.uniform(-0.65, 0.65)
        action = samples.uniform(-1.0, 1.0)
        target = 0.5 * observed + gain * action + 0.04
        core.tick({"obs.signal": observed}, forced_actions={"act.motor": action})
        core.learn({"obs.signal": target})


def _prediction_mae(core: SeedCore, gain: float, *, seed: int = 934) -> float:
    samples = random.Random(seed)
    errors = []
    for _ in range(200):
        observed = samples.uniform(-0.65, 0.65)
        action = samples.uniform(-1.0, 1.0)
        target = 0.5 * observed + gain * action + 0.04
        prediction, _ = core.tick(
            {"obs.signal": observed}, forced_actions={"act.motor": action}
        )
        errors.append(abs(prediction["obs.signal"] - target))
        core.learn({"obs.signal": target}, update=False)
    return sum(errors) / len(errors)


def _goal_mae(core: SeedCore, gain: float) -> float:
    samples = random.Random(917)
    errors = []
    for _ in range(100):
        observed = samples.uniform(-0.45, 0.45)
        goal = samples.uniform(-0.15, 0.15)
        _, actions = core.tick({"obs.signal": observed}, goals={"obs.signal": goal})
        actual = 0.5 * observed + gain * actions[0].value + 0.04
        errors.append(abs(actual - goal))
        core.learn({"obs.signal": actual}, update=False)
    return sum(errors) / len(errors)


def _parameters(core: SeedCore) -> bytes:
    state = core.state_dict()
    return canonical_bytes({
        "nodes": [node["bias"] for node in state["nodes"]],
        "edges": [(edge["weight"], edge["trace"]) for edge in state["edges"]],
        **{key: state[key] for key in
           ("input_weights", "prediction_weights", "prediction_bias", "action_effects",
            "observation_effects")},
    })


def _runtime(tmp_path: Path | None = None, **kwargs) -> SeedRuntime:
    return SeedRuntime.local(
        SeedCore(CoreConfig(seed=11, initial_nodes=4, initial_edges=4)),
        ToySignalOrgan(drift=0.01), checkpoint_dir=tmp_path,
        **kwargs,
    )


def test_seed_determinism_and_independent_snapshot():
    a, b = SeedCore(CoreConfig(seed=7)), SeedCore(CoreConfig(seed=7))
    for _ in range(10):
        assert a.tick({"obs.signal": 0.2}) == b.tick({"obs.signal": 0.2})
        assert a.learn({"obs.signal": -0.1}) == b.learn({"obs.signal": -0.1})
    assert a.state_digest() == b.state_digest()
    snapshot = a.state_dict()
    snapshot["input_weights"]["obs.signal"][0] = 100.0
    assert a.state_digest() == b.state_digest()
    assert a.input_weights["obs.signal"][0] != 100.0


@pytest.mark.parametrize("gain", [-0.4, 0.4])
def test_heldout_prediction_and_goal_selection_improve(gain: float):
    config = CoreConfig(seed=4, initial_nodes=8, initial_edges=16, exploration=0.0)
    trained = SeedCore(config)
    frozen = SeedCore(replace(config, learning_rate=0.0))
    _fit(trained, gain)
    _fit(frozen, gain)
    learned_mae = _prediction_mae(trained.clone(), gain)
    frozen_mae = _prediction_mae(frozen.clone(), gain)
    assert learned_mae < 0.5 * frozen_mae
    assert _goal_mae(trained.clone(), gain) < 0.5 * _goal_mae(frozen.clone(), gain)
    assert math.copysign(1, trained.action_effects["obs.signal"]["act.motor"]) == gain / abs(gain)


def test_grown_node_uses_the_same_program_and_parent_is_unchanged():
    core = SeedCore(CoreConfig(initial_nodes=4, initial_edges=4))
    before = core.state_digest()
    candidate = core.rewrite_candidate(core.propose_rewrite([
        {"op": "add_node"},
        {"op": "program", "node": 4,
         "code": [["const", 0, "1/4"], ["emit", "state", 0], ["halt"]]},
    ]))
    assert core.state_digest() == before
    candidate.tick({"obs.signal": 0.7})
    candidate.learn({"obs.signal": -0.5})
    assert candidate.nodes[-1].state == 0.25
    assert abs(candidate.prediction_weights["obs.signal"][-1]) > 0
    assert core.state_digest() == before


def test_capacity_prevents_growth():
    core = SeedCore(CoreConfig(initial_nodes=4, max_nodes=4, initial_edges=4))
    with pytest.raises(ValueError, match="capacity"):
        core.rewrite_candidate(core.propose_rewrite([{"op": "add_node"}]))


def test_rewrite_without_an_authorized_goal_cannot_replace_the_core():
    runtime = _runtime()
    before = runtime.state_digest()
    proposal = runtime.core.propose_rewrite([{"op": "add_node"}])
    with pytest.raises(GateError, match="authorized"):
        runtime.commit_rewrite(proposal)
    assert runtime.state_digest() == before


def test_stale_rewrite_rejected_after_a_real_event():
    from mind_seed.gate import FiniteContract
    runtime = _runtime()
    runtime.authorize_contract(FiniteContract([{"inputs": {"x": 1}, "outputs": {"y": 1}}]))
    proposal = runtime.core.propose_rewrite([{"op": "add_node"}])
    runtime.tick()
    before = runtime.core.state_digest()
    with pytest.raises(ValueError, match="stale"):
        runtime.commit_rewrite(proposal)
    assert runtime.core.state_digest() == before


@pytest.mark.parametrize("split", [2, 4, 6, 10])
def test_restore_continues_identical_event_trajectory(tmp_path: Path, split: int):
    uninterrupted = _runtime(tmp_path, checkpoint_every=3, goals={"obs.signal": 0.0})
    for _ in range(split):
        uninterrupted.tick()
    uninterrupted.save_checkpoint()
    restored = SeedRuntime.local(
        SeedCore(CoreConfig(seed=99)), ToySignalOrgan(), checkpoint_dir=tmp_path,
        checkpoint_every=1, budget=1.0,
    )
    assert restored.restore_latest()
    assert restored.state_digest() == uninterrupted.state_digest()
    for _ in range(14):
        assert uninterrupted.tick() == restored.tick()
        assert restored.state_digest() == uninterrupted.state_digest()
    assert restored.core.step_index == split + 14


def test_atomic_checkpoint_keeps_previous_on_replace_failure(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path)
    store.save({"value": "committed"}, 7)

    def fail_replace(*_args):
        raise OSError("simulated interruption before commit")

    monkeypatch.setattr("mind_seed.checkpoint.os.replace", fail_replace)
    with pytest.raises(OSError):
        store.save({"value": "uncommitted"}, 7)
    assert store.latest()[0] == {"value": "committed"}
    assert not list(tmp_path.glob("*.tmp"))


def test_journal_replays_between_periodic_snapshots_and_compacts_at_boundary(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    state = {"sequence": 0, "core": {"events": []}, "records": {}}
    store.save(state, 0)
    for sequence in range(1, 4):
        next_state = {
            "sequence": sequence,
            "core": {"events": [*state["core"]["events"], {"time": sequence}]},
            "records": {**state["records"], f"r{sequence}": {"evaluation": None}},
        }
        store.commit(next_state, state, sequence, interval=3)
        state = next_state
        loaded, meta = CheckpointStore(tmp_path).latest()
        assert loaded == state
        assert meta["step"] == sequence
        if sequence < 3:
            assert not (tmp_path / f"checkpoint_{sequence:012d}.json").exists()
        else:
            assert (tmp_path / f"checkpoint_{sequence:012d}.json").exists()
    assert list(store.journal.glob("transaction_*.json")) == []


def test_durable_journal_commit_survives_snapshot_compaction_failure(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path)
    previous = {"sequence": 0, "value": "old"}
    store.save(previous, 0)

    def fail_snapshot(*_args, **_kwargs):
        raise OSError("simulated snapshot interruption")

    monkeypatch.setattr(store, "_write_snapshot", fail_snapshot)
    state = {"sequence": 1, "value": "new"}
    result = store.commit(state, previous, 1, interval=1)
    assert result["step"] == 1
    assert "simulated snapshot interruption" in store.last_snapshot_error
    assert CheckpointStore(tmp_path).latest()[0] == state


def test_failed_forced_snapshot_keeps_writer_head_usable(tmp_path: Path, monkeypatch):
    store = CheckpointStore(tmp_path)
    previous = {"sequence": 0, "value": "old"}
    store.save(previous, 0)
    before = store.latest()

    def fail_snapshot(*_args, **_kwargs):
        raise OSError("simulated forced snapshot interruption")

    monkeypatch.setattr(store, "_write_snapshot", fail_snapshot)
    with pytest.raises(OSError, match="forced snapshot"):
        store.snapshot({"sequence": 0, "value": "migration"}, 0)
    monkeypatch.undo()
    state = {"sequence": 1, "value": "next"}
    store.commit(state, previous, 1, interval=8)
    assert CheckpointStore(tmp_path).latest()[0] == state
    assert before[0] == previous


def test_latest_corruption_is_an_error_and_partial_temp_is_ignored(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    assert store.latest() is None
    store.save({"value": "old"}, 1)
    latest = tmp_path / "checkpoint_000000000002.json"
    latest.write_text("{broken", encoding="utf-8")
    with pytest.raises(CheckpointError):
        store.latest()
    latest.unlink()
    (tmp_path / ".checkpoint_uncommitted.tmp").write_text("partial", encoding="utf-8")
    assert store.latest()[0] == {"value": "old"}


@pytest.mark.parametrize("field", ["edge", "vector", "capability", "event"])
def test_semantically_invalid_checkpoint_does_not_mutate_runtime(tmp_path: Path, field: str):
    saved = _runtime(tmp_path, goals={"obs.signal": 0.0})
    for _ in range(3):
        saved.tick()
    state = saved.state_dict()
    if field == "edge":
        state["core"]["edges"][0]["source"] = -1
    elif field == "vector":
        state["core"]["input_weights"]["obs.signal"].pop()
    elif field == "capability":
        state["capability"]["organ_id"] = "different.organ"
    else:
        state["core"]["events"][0]["time"] = -1
    saved.checkpoints.save(state, saved.core.step_index)
    target = _runtime(tmp_path)
    before = target.state_digest()
    with pytest.raises(CheckpointError):
        target.restore_latest()
    assert target.state_digest() == before


@pytest.mark.parametrize("proposal,budget", [
    (ActionProposal("unknown", 0.0), 10.0),
    (ActionProposal("act.motor", float("nan")), 10.0),
    (ActionProposal("act.motor", 0.0, float("nan")), 10.0),
    (ActionProposal("act.motor", 0.0, float("inf")), 10.0),
    (ActionProposal("act.motor", 0.0, -1.0), 10.0),
    (ActionProposal("act.motor", 2.0), 10.0),
    (ActionProposal("act.motor", 0.0), float("nan")),
    (ActionProposal("act.motor", 0.0), -1.0),
    (ActionProposal("act.motor", 0.0), 0.0),
])
def test_gate_fails_closed(proposal: ActionProposal, budget: float):
    with pytest.raises(GateError):
        SafetyGate({"act.motor": (-1.0, 1.0)}).approve_actions(
            [proposal], remaining_budget=budget
        )


def test_duplicate_actions_fail_closed():
    gate = SafetyGate({"act.motor": (-1.0, 1.0)})
    with pytest.raises(GateError):
        gate.approve_actions([ActionProposal("act.motor", 0.0)] * 2, remaining_budget=10.0)


def test_budget_rejection_does_not_advance_core_or_organ():
    runtime = _runtime(budget=0.01, goals={"obs.signal": 0.0})
    before = runtime.state_digest()
    with pytest.raises(GateError):
        runtime.tick()
    assert runtime.state_digest() == before


def test_invalid_observation_is_rejected_without_advancement():
    runtime = _runtime(goals={"obs.signal": 0.0})
    runtime.organ.signal = float("nan")
    before = runtime.core.state_digest()
    with pytest.raises(ValueError):
        runtime.tick()
    assert runtime.core.state_digest() == before
    assert runtime.organ.step_index == 0


def test_organ_failure_latches_halt_and_never_retries(tmp_path: Path):
    class FailingOrgan(ToySignalOrgan):
        def execute(self, actions):
            super().execute(actions)
            raise OSError("effect happened but acknowledgement was lost")

    runtime = SeedRuntime.local(SeedCore(), FailingOrgan(), checkpoint_dir=tmp_path,
                                goals={"obs.signal": 0.0})
    with pytest.raises(RuntimeError):
        runtime.tick()
    assert runtime.organ.step_index == 1
    with pytest.raises(RuntimeError):
        runtime.tick()
    assert runtime.organ.step_index == 1
    restored = SeedRuntime.local(SeedCore(), FailingOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.halted is not None
    with pytest.raises(RuntimeError):
        restored.tick()
    assert restored.organ.step_index == 1


def test_new_organ_channels_bind_without_core_code_changes_and_preserve_state(tmp_path: Path):
    class OtherOrgan(ToySignalOrgan):
        def describe(self):
            return CapabilitySpec("other", ("new.signal",), {"new.motor": (-1.0, 1.0)})

        def observe(self):
            return {"new.signal": self.signal}

        def execute(self, actions):
            motor = actions["new.motor"]
            self.signal = max(-1.0, min(1.0, self.signal + 0.2 * motor))
            self.step_index += 1
            return self.observe()

    runtime = _runtime(tmp_path, goals={"obs.signal": 0.0})
    for _ in range(3):
        runtime.tick()
    old_weights = runtime.core.input_weights["obs.signal"][:]
    states = [node.state for node in runtime.core.nodes]
    step = runtime.core.step_index
    runtime.set_goals({})
    runtime.attach_organ(OtherOrgan())
    assert [node.state for node in runtime.core.nodes] == states
    assert runtime.core.step_index == step
    assert runtime.core.input_weights["obs.signal"] == old_weights
    runtime.set_goals({"new.signal": 0.0})
    runtime.tick()
    runtime.save_checkpoint()
    restored = SeedRuntime.local(SeedCore(), OtherOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    runtime.checkpoints = None  # only the restored continuation writes this directory
    assert restored.tick() == runtime.tick()


def test_same_length_channel_names_have_different_initial_parameters():
    core = SeedCore(prediction_channels=("port.a", "port.b"))
    assert core.input_weights["port.a"] != core.input_weights["port.b"]


def _cli(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "mind_seed.cli", "demo", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"}, timeout=30,
    )


def test_cli_process_resume_matches_uninterrupted_run_and_refuses_cold_start(tmp_path: Path):
    split_dir, full_dir = tmp_path / "split", tmp_path / "full"
    options = ("--seed", 19, "--checkpoint-every", 4, "--target", 0, "--quiet")
    first = _cli("--steps", 8, "--checkpoint-dir", split_dir, *options)
    assert first.returncode == 0, first.stderr
    resumed = _cli("--resume", "--steps", 9, "--checkpoint-dir", split_dir, "--quiet")
    assert resumed.returncode == 0, resumed.stderr
    full = _cli("--steps", 17, "--checkpoint-dir", full_dir, *options)
    assert full.returncode == 0, full.stderr
    split_summary, full_summary = json.loads(resumed.stdout), json.loads(full.stdout)
    assert split_summary["start_step"] == 8
    assert split_summary["end_step"] == 17
    assert split_summary["runtime_digest"] == full_summary["runtime_digest"]
    assert _cli("--steps", 1, "--checkpoint-dir", split_dir).returncode == 2
    assert _cli("--resume", "--steps", 1, "--checkpoint-dir", tmp_path / "missing").returncode == 2


def test_json_serialization_rejects_nonfinite_state():
    with pytest.raises(ValueError):
        canonical_bytes({"value": float("nan")})


# ---------------------------------------------------------------------------
# add_node inheritance growth (SEED_CONTRACT §2.1): the child inherits one
# parent's mechanism plus a small deterministic mutation, and is born silent
# on the readout so the birth preserves the whole readout function.
# ---------------------------------------------------------------------------

def test_add_node_net2net_preserves_function():
    """Net2WiderNet growth (SEED_CONTRACT §10): child inherits parent
    bias/input/gate within the 1% mutation; outgoing recurrent edges and readout
    P/J are SPLIT parent/child each half (total drive unchanged at birth); the
    child is alive (nonzero readout), not a silent zero-fixed-point."""
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=2, seed=42))
    parent_index = core.rewrite_count % core.node_count  # deterministic rotation
    parent = core.nodes[parent_index]
    amplitude = 0.01 * core.config.weight_limit
    index = core.node_count  # 2 before adding

    candidate = core.rewrite_candidate(core.propose_rewrite([{"op": "add_node"}]))
    child = candidate.nodes[index]
    # Bias / input / gate inherit the parent within the mutation amplitude.
    assert abs(child.bias - parent.bias) <= amplitude + 1e-12
    for ch in candidate.prediction_channels:
        assert abs(candidate.input_weights[ch][index]
                   - core.input_weights[ch][parent_index]) <= amplitude + 1e-12
        assert abs(candidate.gate_weights[ch][index]
                   - core.gate_weights[ch][parent_index]) <= amplitude + 1e-12
        # Readout split: parent halved, child equals the halved parent (alive).
        orig = core.prediction_weights[ch][parent_index]
        assert abs(candidate.prediction_weights[ch][parent_index] - orig / 2.0) <= 1e-12
        assert abs(candidate.prediction_weights[ch][index] - orig / 2.0) <= 1e-12
    for ch in core.conditional_effects:
        for action in core.conditional_effects[ch]:
            orig = core.conditional_effects[ch][action][parent_index]
            assert abs(candidate.conditional_effects[ch][action][parent_index]
                       - orig / 2.0) <= 1e-12
            assert abs(candidate.conditional_effects[ch][action][index]
                       - orig / 2.0) <= 1e-12
    # Mechanism syntax and activation are inherited.
    assert child.program == parent.program
    assert candidate.previous_state[index] == parent.state
    # Outgoing recurrent edges split: parent->t halved and child->t = half.
    cand_map = {(e.source, e.target): e.weight for e in candidate.edges}
    for e in core.edges:
        if e.source == parent_index and e.target != parent_index:
            assert abs(cand_map[(parent_index, e.target)] - e.weight / 2.0) <= 1e-12
            assert abs(cand_map[(index, e.target)] - e.weight / 2.0) <= 1e-12
        elif e.source == parent_index and e.target == parent_index:
            # self-loop splits four ways, each w/2
            for pair in ((parent_index, parent_index), (index, index),
                         (parent_index, index), (index, parent_index)):
                assert abs(cand_map[pair] - e.weight / 2.0) <= 1e-12
    # Deterministic reproducibility: the same base yields the same birth.
    again = core.rewrite_candidate(core.propose_rewrite([{"op": "add_node"}]))
    assert again.state_digest() == candidate.state_digest()


def test_add_node_state_nonzero_after_tick():
    """New node reaches nonzero state on the first tick (not stuck at fixed point)."""
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0, seed=42))
    candidate = core.rewrite_candidate(core.propose_rewrite([{"op": "add_node"}]))
    candidate.bind_channels(["obs.signal"], [])
    candidate.tick({"obs.signal": 0.5})
    # The grown node has nonzero input weights, so it must respond to a nonzero observation.
    assert candidate.nodes[-1].state != 0.0


def test_gated_transition_false_ignores_gate_weights():
    """Additive control (SEED_LEARNING_THEORY §14): with gated_transition=False
    the multiplicative gate term is disabled, so nonzero gate_weights produce the
    same state as zero gate_weights (purely additive dynamics)."""
    config = CoreConfig(seed=3, initial_nodes=3, initial_edges=0, gated_transition=False)
    a = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    b = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    for core in (a, b):
        for node, value in zip(core.nodes, (0.4, -0.3, 0.2)):
            node.state = value
    a.gate_weights["obs.x"] = [2.0, -1.5, 1.0]
    b.gate_weights["obs.x"] = [0.0, 0.0, 0.0]
    a._activate({"obs.x": 0.7})
    b._activate({"obs.x": 0.7})
    assert [n.state for n in a.nodes] == [n.state for n in b.nodes]


def test_gated_transition_false_freezes_gate_learning():
    """With gated_transition=False the gate weights g_ic are not learned (the
    additive control stays additive even under error-driven credit). The buildup
    makes gate eligibility nonzero so credit actually reaches g_ic (verified:
    the same setup with gated_transition=True does move g_ic)."""
    config = CoreConfig(seed=3, initial_nodes=3, initial_edges=2,
                        gated_transition=False, learning_rate=0.5)
    core = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    core.add_result_channel("ev.y")
    for _ in range(6):
        core.tick({"obs.x": 0.6}, forced_actions={"act.x": 1.0})
        ctx = core.capture_context()
        core.learn({"obs.x": 0.6}, update=False)
        core.learn_result(ctx, {"ev.y": 1.0})
    core.gate_weights["obs.x"] = [0.5, -0.5, 0.3]
    before = list(core.gate_weights["obs.x"])
    core.tick({"obs.x": 0.6}, forced_actions={"act.x": 1.0})
    ctx = core.capture_context()
    core.learn({"obs.x": 0.6}, update=False)
    core.learn_result(ctx, {"ev.y": 1.0})
    assert core.gate_weights["obs.x"] == before


def test_gated_transition_default_true_keeps_gate_active():
    """Backward compatibility: default gated_transition=True keeps the S0.1 gate
    active (nonzero gate_weights change the state vs zero gate_weights)."""
    assert CoreConfig().gated_transition is True
    config = CoreConfig(seed=3, initial_nodes=3, initial_edges=0)
    a = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    b = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    for core in (a, b):
        for node, value in zip(core.nodes, (0.4, -0.3, 0.2)):
            node.state = value
    a.gate_weights["obs.x"] = [2.0, -1.5, 1.0]
    b.gate_weights["obs.x"] = [0.0, 0.0, 0.0]
    a._activate({"obs.x": 0.7})
    b._activate({"obs.x": 0.7})
    assert [n.state for n in a.nodes] != [n.state for n in b.nodes]


def test_gated_transition_false_gate_weights_inert_under_learning():
    """Additive control (SEED_LEARNING_THEORY §14): with gated_transition=False
    gate_weights must be completely inert, including through the full-RTRL
    eligibility Jacobian. Growth inheritance can leave nonzero g_ic on an
    additive core; perturbing them must not change any observable behavior
    (predictions, states, edges, input weights, biases) under an identical
    tick/learn/learn_result stream. Restricted measurement, not subject run."""
    config = CoreConfig(seed=3, initial_nodes=3, initial_edges=2,
                        gated_transition=False, exploration=0.0, learning_rate=0.5)
    a = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    b = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    for core in (a, b):
        core.add_result_channel("ev.y")
    # The only difference between the cores: a's gate weights are perturbed.
    a.gate_weights["obs.x"] = [0.7, -0.9, 1.3]
    samples = random.Random(123)
    for _ in range(8):
        observed = samples.uniform(-0.6, 0.6)
        action = samples.uniform(-1.0, 1.0)
        target = samples.uniform(-0.8, 0.8)
        pa, _ = a.tick({"obs.x": observed}, forced_actions={"act.x": action})
        pb, _ = b.tick({"obs.x": observed}, forced_actions={"act.x": action})
        assert pa == pb
        assert [n.state for n in a.nodes] == [n.state for n in b.nodes]
        for core in (a, b):
            ctx = core.capture_context()
            core.learn({"obs.x": target})
            core.learn_result(ctx, {"ev.y": 1.0})
    assert [e.weight for e in a.edges] == [e.weight for e in b.edges]
    assert a.input_weights == b.input_weights
    assert [n.bias for n in a.nodes] == [n.bias for n in b.nodes]


def test_gated_transition_true_gate_weights_change_learning():
    """Sanity for the inertness fix: with gated_transition=True the gate stays
    active in both the forward dynamics and the eligibility Jacobian, so the
    same gate perturbation DOES change observable learning outcomes."""
    config = CoreConfig(seed=3, initial_nodes=3, initial_edges=2,
                        gated_transition=True, exploration=0.0, learning_rate=0.5)
    a = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    b = SeedCore(config, prediction_channels=("obs.x",), action_channels=("act.x",))
    for core in (a, b):
        core.add_result_channel("ev.y")
    a.gate_weights["obs.x"] = [0.7, -0.9, 1.3]
    samples = random.Random(123)
    for _ in range(8):
        observed = samples.uniform(-0.6, 0.6)
        action = samples.uniform(-1.0, 1.0)
        target = samples.uniform(-0.8, 0.8)
        for core in (a, b):
            core.tick({"obs.x": observed}, forced_actions={"act.x": action})
            ctx = core.capture_context()
            core.learn({"obs.x": target})
            core.learn_result(ctx, {"ev.y": 1.0})
    assert [n.state for n in a.nodes] != [n.state for n in b.nodes]
    assert [e.weight for e in a.edges] != [e.weight for e in b.edges]


def test_add_node_prediction_weight_changes_after_learn():
    """New node prediction weight is updated by learn (nonzero init enables learning)."""
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0, seed=42))
    candidate = core.rewrite_candidate(core.propose_rewrite([{"op": "add_node"}]))
    candidate.bind_channels(["obs.signal"], [])
    candidate.tick({"obs.signal": 0.5})
    pw_before = candidate.prediction_weights["obs.signal"][-1]
    candidate.learn({"obs.signal": -0.5})
    pw_after = candidate.prediction_weights["obs.signal"][-1]
    assert pw_before != pw_after, "prediction_weight must change after learn"
