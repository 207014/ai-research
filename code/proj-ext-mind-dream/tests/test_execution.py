"""Execution refinement: exact bytes, bounded derivation reuse and durable deltas."""

import copy
import json

import pytest

from mind_seed import CharacterOrgan, GoalSpec, SeedCore, SeedRuntime
from mind_seed.checkpoint import CheckpointStore, CheckpointError
from mind_seed.machine import ExecutionProof, ProofError, execute
from mind_seed.schema import Event, canonical_bytes, freeze_json, thaw_json


def test_owned_encoding_preserves_exact_json_and_public_snapshot_independence():
    plain = {"escaped": "中文\n\\\"", "bits": [True, False, None, -0.0, 1e-15],
             "nested": {"value": [1, "x" * 10000]}}
    owned = freeze_json(plain)
    expected = json.dumps(plain, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert canonical_bytes(owned) == expected and owned.byte_length == len(expected)
    numeric_keys = {1: "one", 2: "two"}
    assert canonical_bytes(freeze_json(numeric_keys)) == canonical_bytes(numeric_keys)
    assert copy.deepcopy(owned) is owned
    plain["nested"]["value"][0] = 9
    assert owned["nested"]["value"][0] == 1
    with pytest.raises(TypeError):
        owned["nested"]["value"].append(2)
    public = thaw_json(owned)
    public["nested"]["value"].append(3)
    assert len(owned["nested"]["value"]) == 2
    core = SeedCore()
    core.integrate_event(Event(0, "fixture", "observation", {"x": [1]}, "fixture"))
    clone = core.clone()
    assert clone.events[0] is core.events[0]
    state = core.state_dict()
    state["events"][0]["payload"]["x"].append(2)
    assert core.all_events()[0]["payload"]["x"] == [1]


@pytest.mark.parametrize("old,new", [(0, 0.0), (0.0, -0.0), (1, 1.0), (False, 0)])
def test_journal_preserves_numeric_encoding_and_machine_binding(tmp_path, old, new):
    store = CheckpointStore(tmp_path)
    core = SeedCore()
    core.compute({"activation": 0.25, "unused": old})
    previous = {"sequence": 0, "core": core.state_dict(),
                "value": old, "nested": [{"value": old}]}
    store.save(previous, 0)
    core.compute({"activation": 0.25, "unused": new})
    current = {"sequence": 1, "core": core.state_dict(),
               "value": new, "nested": [{"value": new}]}
    store.commit(current, previous, 1, interval=32)
    restored, _ = CheckpointStore(tmp_path).latest()
    assert canonical_bytes(restored) == canonical_bytes(current)
    assert canonical_bytes(SeedCore.from_state_dict(restored["core"]).state_dict()) == canonical_bytes(core.state_dict())


def test_pending_delta_copies_authenticated_previous_core_before_any_mutation(tmp_path):
    store = CheckpointStore(tmp_path)
    core = {"events": [{"time": 0}], "memory": {"large": "x" * 1048576}}
    previous = {"sequence": 0, "core": core, "pending_effect": None}
    store.save(previous, 0)
    current = {"sequence": 1, "core": {**core, "events": [*core["events"], {"time": 1}]},
               "pending_effect": {"id": "fixture", "staged": {
                   **core, "events": [*core["events"], {"time": 2}]}}}
    store.commit(current, previous, 1, interval=32)
    transaction = next(store.journal.glob("transaction_*.json"))
    assert transaction.stat().st_size < 4096
    assert any(op["op"] == "copy" for op in json.loads(transaction.read_text())["delta"])
    assert CheckpointStore(tmp_path).latest()[0] == current


@pytest.mark.parametrize("fault", ["missing", "corrupt"])
def test_journal_gap_and_tampering_are_rejected(tmp_path, fault):
    store = CheckpointStore(tmp_path)
    state = {"sequence": 0, "value": 0}
    store.save(state, 0)
    for sequence in (1, 2, 3):
        following = {"sequence": sequence, "value": sequence}
        store.commit(following, state, sequence, interval=32)
        state = following
    path = sorted(store.journal.glob("transaction_*.json"))[1]
    if fault == "missing":
        path.unlink()
    else:
        record = json.loads(path.read_text())
        record["delta"][0]["value"] = 999
        path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(CheckpointError, match="gap|digest"):
        CheckpointStore(tmp_path).latest()


def test_instruction_dag_reuses_only_equal_bindings_and_preserves_logical_clock(monkeypatch):
    code = [["const", 0, 3], ["emit", "answer", 0], ["halt"]]
    options = {"context": b"fixture" * 10000, "fuel": 8}
    plain = execute(code, {}, **options)
    with ExecutionProof() as producer:
        first = execute(code, {}, **options)
        second = execute(code, {}, **options)
    assert first.state == second.state == plain.state
    assert producer.witnesses[1] == {"ref": 0, "binding": producer.witnesses[0]["binding"]}
    assert producer.steps == 6
    for _ in range(2):  # cold local proof and previously checked pure derivations
        with ExecutionProof(producer.witnesses, step_limit=6) as checker:
            assert execute(code, {}, **options).state == plain.state
            assert execute(code, {}, **options).state == plain.state
        assert checker.steps == 6
    import mind_seed.machine as machine
    with ExecutionProof(producer.witnesses) as checker:
        execute(code, {}, **options)
        monkeypatch.setattr(machine, "_checked_derivations", machine._DerivationCache())
        assert execute(code, {}, **options).state == plain.state
    assert checker.steps == 6
    with pytest.raises(ProofError, match="instruction bound|clock"):
        with ExecutionProof(producer.witnesses, step_limit=5):
            execute(code, {}, **options)
            execute(code, {}, **options)
    bad = copy.deepcopy(producer.witnesses)
    bad[0]["transitions"][0] = "0" * 64
    with pytest.raises(ProofError, match="derivation"):
        with ExecutionProof(bad):
            execute(code, {}, **options)
    with pytest.raises(ProofError, match="binding"):
        with ExecutionProof(producer.witnesses):
            execute(code, {}, context=b"another context", fuel=8)
    bad = [{"ref": 0, "binding": producer.witnesses[0]["binding"]}]
    with pytest.raises(ProofError, match="reference"):
        with ExecutionProof(bad):
            execute(code, {}, **options)


def test_settle_receives_only_the_command_just_settled():
    seen = []

    class Recording(CharacterOrgan):
        def settled_state(self, command_ids):
            seen.append(list(command_ids))
            return super().settled_state(command_ids)

    organ = Recording()
    runtime = SeedRuntime.local(SeedCore(), organ)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.receive(payload=[65], lesson_id="lesson.1", authority="owner")
    record = runtime.tick()
    assert seen == [[record["command_id"]]]
