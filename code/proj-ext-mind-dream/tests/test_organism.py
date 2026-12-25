"""Executable contracts of the single persistent organism."""

from fractions import Fraction
import pytest

from mind_seed.machine import execute
from mind_seed.core import CoreConfig, SeedCore
from mind_seed.gate import FiniteContract, certify_rewrite
from mind_seed.schema import Event
from mind_seed.organ import ToySignalOrgan
from mind_seed.organ import EventOrgan
from mind_seed.runtime import SeedRuntime


def test_fuel_resume_and_memory_are_part_of_the_same_machine_state():
    code = [
        ["input", 0, "x"], ["const", 1, 1], ["load", 2, "sum"],
        ["add", 2, 2, 0], ["store", "sum", 2], ["emit", "prediction", 2], ["halt"],
    ]
    whole = execute(code, {"x": 3}, fuel=32)
    first = execute(code, {"x": 3}, fuel=3)
    assert first.status == "Timeout"
    resumed = execute(code, {"x": 3}, state=first.state, fuel=29)
    assert resumed.state == whole.state
    assert resumed.outputs == {"prediction": "3"}
    assert resumed.state["memory"] == {"sum": "3"}
    again = execute(code, {"x": 4}, memory=resumed.state["memory"], fuel=32)
    assert again.outputs == {"prediction": "7"}


def test_interpreter_bounds_loops_arithmetic_and_host_access():
    assert execute([["jump", 0]], {}, fuel=7).status == "Timeout"
    assert execute([["host", "os.system"]], {}, fuel=7).status == "Invalid"
    assert execute([["const", 0, 1], ["store", "x", 0]], {},
                   fuel=7, capacity=0).status == "MemoryLimit"
    result = execute([["const", 0, "1/3"], ["const", 1, "2/3"],
                      ["add", 0, 0, 1], ["emit", "y", 0], ["halt"]], {}, fuel=8)
    assert Fraction(result.outputs["y"]) == 1


def test_event_memory_exact_evidence_and_program_state_roundtrip():
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=2))
    event = Event(0, "sensor", "observation", {"text": "原始字节"}, "sensor.port")
    core.integrate_event(event)
    core.set_prior([{"0": "3/4", "1": "1/4"}, {"0": "1/4", "1": "3/4"}])
    core.observe_symbol("1")
    assert core.evidence["weights"] == ["1/4", "3/4"]
    code = [["input", 0, "x"], ["load", 1, "sum"], ["add", 0, 0, 1],
            ["store", "sum", 0], ["emit", "y", 0], ["halt"]]
    proposal = core.propose_rewrite([{"op": "program", "node": 0, "code": code}])
    candidate = core.rewrite_candidate(proposal)
    assert candidate.compute({"x": 3}, fuel=32).outputs == {"y": "3"}
    restored = SeedCore.from_state_dict(candidate.state_dict())
    assert restored.state_digest() == candidate.state_digest()
    assert restored.compute({"x": 4}, fuel=32).outputs == {"y": "7"}
    assert restored.events[0]["payload"] == {"text": "原始字节"}
    assert core.nodes[0].program != code


def test_one_rewrite_path_covers_graph_memory_parameters_and_learning_rule():
    core = SeedCore(CoreConfig(initial_nodes=3, initial_edges=3))
    state = core.state_digest()
    proposal = core.propose_rewrite([
        {"op": "parameter", "field": "prediction_bias", "key": "obs.signal", "value": 0.2},
        {"op": "disconnect", "source": 0, "target": 1},
        {"op": "connect", "source": 0, "target": 2, "weight": 0.3},
        {"op": "add_node"},
        {"op": "delete_node", "node": 1},
        {"op": "memory", "key": "learned", "value": {"finite": [1, 2, 3]}},
        {"op": "learning", "field": "learning_rate", "value": 0.02},
    ])
    candidate = core.rewrite_candidate(proposal)
    assert core.state_digest() == state
    assert candidate.node_count == 3
    assert candidate.memory["learned"] == {"finite": [1, 2, 3]}
    assert candidate.config.learning_rate == 0.02
    assert all(e.source < 3 and e.target < 3 for e in candidate.edges)
    assert SeedCore.from_state_dict(candidate.state_dict()).state_digest() == candidate.state_digest()
    core.integrate_event(Event(1, "sensor", "clock", {}, "sensor.port"))
    with pytest.raises(ValueError, match="stale"):
        core.rewrite_candidate(proposal)


def test_finite_contract_recomputes_value_and_rejects_forged_certificate():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    wrong = [["const", 0, 0], ["emit", "y", 0], ["halt"]]
    core = core.rewrite_candidate(core.propose_rewrite([{"op": "program", "node": 0, "code": wrong}]))
    contract = FiniteContract(
        [{"inputs": {"x": i}, "outputs": {"y": i}} for i in (-1, 0, 1)],
        fuel=32, capacity=16,
    )
    proposal = core.propose_rewrite([
        {"op": "program", "node": 0,
         "code": [["input", 0, "x"], ["emit", "y", 0], ["halt"]]},
    ])
    certificate = certify_rewrite(core, proposal, contract)
    assert Fraction(certificate["candidate_value"]) > Fraction(certificate["baseline_value"])
    from mind_seed.gate import verify_rewrite
    assert verify_rewrite(core, proposal, contract, certificate)
    certificate["candidate_value"] = "999"
    assert not verify_rewrite(core, proposal, contract, certificate)
    # Changing only the claimed proposal source must invalidate the certificate.
    certificate = certify_rewrite(core, proposal, contract)
    assert certificate["proposal_source"] == proposal.source
    certificate["proposal_source"] = "fixed_grammar"
    assert not verify_rewrite(core, proposal, contract, certificate)


def test_single_core_discovers_a_program_and_resumes_after_restart(tmp_path):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    contract = FiniteContract(
        [{"inputs": {"x": i}, "outputs": {"y": i}} for i in (-1, 0, 1)], fuel=32,
    )
    runtime = SeedRuntime.local(core, ToySignalOrgan(), budget=1000,
                          checkpoint_dir=tmp_path)
    runtime.authorize_contract(contract)
    records = [runtime.search_once() for _ in range(2)]
    assert any(r["accepted"] for r in records)
    assert runtime.core.compute({"x": 7}, fuel=32).outputs == {"y": "7"}
    runtime.save_checkpoint()
    restored = SeedRuntime.local(SeedCore(), ToySignalOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    assert restored.think({"x": 8}, fuel=32)["outputs"] == {"y": "8"}


def test_pending_action_is_durable_before_effect_and_unknown_never_replays(tmp_path):
    class LostAcknowledgement(ToySignalOrgan):
        def execute(self, actions):
            saved, _ = runtime.checkpoints.latest()
            assert saved["pending_effect"] is not None
            super().execute(actions)
            raise OSError("acknowledgement lost")

    organ = LostAcknowledgement()
    runtime = SeedRuntime.local(SeedCore(), organ, checkpoint_dir=tmp_path,
                                goals={"obs.signal": 0.0})
    with pytest.raises(RuntimeError):
        runtime.tick()
    assert organ.step_index == 1
    assert runtime.reconcile_pending()["status"] == "UNRESOLVED"
    assert organ.step_index == 1


def test_lifetime_risk_is_not_refreshed_by_epoch_or_restart(tmp_path):
    runtime = SeedRuntime.local(SeedCore(), ToySignalOrgan(), checkpoint_dir=tmp_path, risk_limit="1/10")
    runtime.authorize_epoch("1/20")
    runtime.authorize_epoch("1/20")
    with pytest.raises(Exception, match="lifetime"):
        runtime.authorize_epoch("1/100")
    restored = SeedRuntime.local(SeedCore(), ToySignalOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.risk.state_dict() == runtime.risk.state_dict()


def test_crash_after_effect_is_reconciled_from_external_receipt_without_reexecution(tmp_path):
    external = {}

    class DurableOrgan(ToySignalOrgan):
        def execute_command(self, command_id, actions):
            if command_id not in external:
                external[command_id] = {"status": "done", "result": super().execute(actions)}
                raise SystemExit("hard process interruption before acknowledgement")
            return external[command_id]["result"]

        def query_command(self, command_id):
            return external.get(command_id, {"status": "unknown"})

    runtime = SeedRuntime.local(SeedCore(), DurableOrgan(), checkpoint_dir=tmp_path,
                                goals={"obs.signal": 0.0})
    with pytest.raises(SystemExit):
        runtime.tick()
    restored = SeedRuntime.local(SeedCore(), DurableOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.pending_effect is not None
    assert restored.reconcile_pending()["status"] == "SETTLED"
    assert len(external) == 1
    assert restored.core.step_index == 1
    assert len(restored.core.events) == 2


def test_failed_atomic_rewrite_commit_does_not_change_live_core(tmp_path, monkeypatch):
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
                          ToySignalOrgan(), checkpoint_dir=tmp_path)
    runtime.authorize_contract(FiniteContract([{"inputs": {"x": 1}, "outputs": {"y": 1}}]))
    proposal = runtime.core.propose_rewrite([
        {"op": "program", "node": 0, "code": [["input", 0, "x"], ["emit", "y", 0], ["halt"]]},
    ])
    before = runtime.state_digest()

    def fail(*args, **kwargs):
        raise OSError("atomic replacement unavailable")

    monkeypatch.setattr(runtime.checkpoints, "commit", fail)
    with pytest.raises(OSError):
        runtime.commit_rewrite(proposal)
    assert runtime.state_digest() == before


def test_learning_algorithm_itself_can_be_replaced_and_certified():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, learning_rate=0.0))
    contract = FiniteContract(
        [{"inputs": {"obs.signal": 0}, "outputs": {"obs.signal": "1/2"}} for _ in range(4)],
        sequential=True, entry="prediction",
    )
    learner = [
        ["input", 0, "error.obs.signal"], ["input", 1, "parameter.0"],
        ["add", 0, 0, 1], ["emit", "set.0", 0], ["halt"],
    ]
    proposal = core.propose_rewrite([{"op": "learning_program", "code": learner}])
    proof = certify_rewrite(core, proposal, contract)
    assert proof["strict_improvement"]
    candidate = core.rewrite_candidate(proposal)
    candidate.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    candidate.learn({"obs.signal": 0.5})
    assert candidate.prediction_bias["obs.signal"] != core.prediction_bias["obs.signal"]
    restored = SeedCore.from_state_dict(candidate.state_dict())
    assert restored.learning_program == learner
    assert restored.learning_state == candidate.learning_state


def test_event_memory_reorganizes_losslessly_under_the_same_rewrite_gate():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, event_capacity=4))
    for i in range(4):
        core.integrate_event(Event(i, "sensor", "observation", {"symbol": i}, "sensor"))
    original = core.all_events()
    contract = FiniteContract([{"inputs": {"activation": 0}, "outputs": {"state": 0}}])
    proposal = core.propose_rewrite([{"op": "pack_events"}])
    certificate = certify_rewrite(core, proposal, contract)
    assert certificate["equivalent"]
    candidate = core.rewrite_candidate(proposal)
    assert candidate.events == []
    assert candidate.all_events() == original
    candidate.integrate_event(Event(4, "sensor", "clock", {}, "sensor"))
    restored = SeedCore.from_state_dict(candidate.state_dict())
    assert restored.all_events()[:4] == original
    with pytest.raises(ValueError, match="backwards"):
        restored.integrate_event(Event(0, "sensor", "clock", {}, "sensor"))


def test_packed_history_can_exceed_stored_core_encoding_capacity():
    from mind_seed.schema import canonical_bytes

    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, event_capacity=300))
    original = []
    for batch in range(2):
        for index in range(300):
            event = Event(batch * 300 + index, "sensor", "observation",
                          {"value": "x" * 16000}, "sensor")
            core.integrate_event(event)
            original.append(event.state_dict())
        assert len(canonical_bytes(core.state_dict())) < core.config.encoding_capacity
        core = core.rewrite_candidate(core.propose_rewrite([{"op": "pack_events"}]))
    assert len(canonical_bytes(original)) > core.config.encoding_capacity
    assert len(canonical_bytes(core.state_dict())) < core.config.encoding_capacity
    restored = SeedCore.from_state_dict(core.state_dict())
    assert restored.all_events() == original
    restored.integrate_event(Event(600, "sensor", "clock", {}, "sensor"))
    assert restored.all_events()[:-1] == original


@pytest.mark.parametrize("damage", ["truncated", "trailing"])
def test_event_archive_rejects_incomplete_or_trailing_stream(damage):
    import base64
    import zlib

    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    packed = zlib.compress(b"[]")
    packed = packed[:-1] if damage == "truncated" else packed + b"trailing"
    state = core.state_dict()
    state["event_archive"] = base64.b64encode(packed).decode("ascii")
    with pytest.raises(ValueError, match="archive.*incomplete"):
        SeedCore.from_state_dict(state)


def test_arbitrary_event_port_uses_same_runtime_and_preserves_raw_experience(tmp_path):
    port = EventOrgan(channels=2)
    port.push({"text": "新器官不知道是什么", "pixels": [1, 9, 4]})
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=2, initial_edges=2)),
                          port, checkpoint_dir=tmp_path,
                          goals={key: 0.0 for key in port.describe().observation_channels})
    runtime.tick()
    history = runtime.core.all_events()
    assert history[0]["payload"]["value"]["text"] == "新器官不知道是什么"
    restored = SeedRuntime.local(SeedCore(), EventOrgan(channels=2), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    for _ in range(3):
        runtime.checkpoints = None  # pure comparison, never a second writer
        assert restored.tick() == runtime.tick()


def test_node_program_actions_still_pass_the_single_gate():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    core = core.rewrite_candidate(core.propose_rewrite([{
        "op": "program", "node": 0,
        "code": [["const", 0, "1/4"], ["emit", "state", 0],
                 ["emit", "action.act.motor", 0], ["halt"]],
    }]))
    runtime = SeedRuntime.local(core, ToySignalOrgan(drift=0, action_gain=1),
                                goals={"obs.signal": 0.0})
    record = runtime.tick()
    assert record["actions"] == {"act.motor": 0.25}
    assert runtime.organ.signal == 0.25


def test_rewrite_cost_is_part_of_the_declared_value():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    contract = FiniteContract(
        [{"inputs": {"x": 1}, "outputs": {"y": 1}}], migration_byte_cost="1",
    )
    proposal = core.propose_rewrite([
        {"op": "program", "node": 0, "code": [["input", 0, "x"], ["emit", "y", 0], ["halt"]]},
    ])
    certificate = certify_rewrite(core, proposal, contract)
    assert certificate["candidate_value"] == "0"
    assert not certificate["strict_improvement"]


def test_learning_computation_is_resumed_from_its_saved_instruction():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, learning_rate=0, machine_fuel=2))
    learner = [["const", 0, "1/3"], ["const", 1, 1],
               ["mul", 0, 0, 1], ["emit", "set.0", 0], ["halt"]]
    core = core.rewrite_candidate(core.propose_rewrite([{"op": "learning_program", "code": learner}]))
    for i in range(3):
        core.tick({"obs.signal": 0})
        core.learn({"obs.signal": 0.5})
        core = SeedCore.from_state_dict(core.state_dict())
    assert core.prediction_bias["obs.signal"] == float(Fraction(1, 3))


def test_retained_experience_is_readable_by_the_cores_own_program():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    core.integrate_event(Event(0, "port", "observation", {"word": "past"}, "port"))
    data = core.retained_context()
    offset = data.index(b"past")
    core = core.rewrite_candidate(core.propose_rewrite([{
        "op": "program", "node": 0,
        "code": [["const", 0, offset], ["recall", 1, 0], ["emit", "byte", 1], ["halt"]],
    }]))
    result = core.compute({}, fuel=16)
    assert int(result.outputs["byte"]) == ord("p")
    assert core.all_events()[0]["payload"] == {"word": "past"}


def test_cognitive_program_can_propose_rewrites_but_cannot_commit_them():
    import json
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    operations = [{"op": "memory", "key": "created", "value": 7}]
    encoded = json.dumps(operations, separators=(",", ":")).encode("utf-8")
    code = []
    for i, value in enumerate(encoded):
        code.extend([["const", 0, value], ["emit", f"rewrite.{i}", 0]])
    code.append(["halt"])
    core = core.rewrite_candidate(core.propose_rewrite([{"op": "program", "node": 0, "code": code}]))
    core.compute({}, fuel=256)
    core.search_cursor = 2
    proposal = core.next_rewrite(FiniteContract([{"inputs": {}, "outputs": {"x": 0}}]))
    assert proposal.operations == operations
    assert "created" not in core.memory
    candidate = core.rewrite_candidate(proposal)
    assert candidate.memory["created"] == 7


def test_real_result_updates_the_authorized_finite_prior_in_the_same_runtime():
    from mind_seed.schema import canonical_bytes
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    symbol = canonical_bytes({"obs.signal": 0.5}).decode("utf-8")
    core.set_prior([{symbol: "3/4", "other": "1/4"},
                    {symbol: "1/4", "other": "3/4"}])
    runtime = SeedRuntime.local(core, ToySignalOrgan(signal=0.5, drift=0, action_gain=0),
                                goals={"obs.signal": 0.0})
    runtime.tick()
    assert runtime.core.evidence["weights"] == ["3/4", "1/4"]
    runtime.tick()
    assert runtime.core.evidence["weights"] == ["9/10", "1/10"]


def test_certified_search_cli_resumes_the_same_cursor_in_another_process(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path
    contract_file = tmp_path / "contract.json"
    contract_file.write_text(json.dumps({
        "samples": [{"inputs": {"x": value}, "outputs": {"y": value}} for value in (-1, 0, 1)],
        "fuel": 32,
    }), encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    prefix = [sys.executable, "-m", "mind_seed.cli", "contract"]
    split, whole = tmp_path / "split", tmp_path / "whole"

    def run(args):
        completed = subprocess.run(prefix + args, cwd=root, capture_output=True,
                                   text=True, timeout=30)
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    run(["--contract", str(contract_file), "--steps", "1", "--checkpoint-dir", str(split)])
    restored = run(["--resume", "--steps", "2", "--checkpoint-dir", str(split)])
    continuous = run(["--contract", str(contract_file), "--steps", "3", "--checkpoint-dir", str(whole)])
    assert restored["runtime_digest"] == continuous["runtime_digest"]
    assert restored["search_cursor"] == 3
