"""C17 ownership checks on synthetic memory using the actual core methods.

No clone/undo monkeypatches: missing production integration must fail here.
These tests are finite engineering checks, not training or capability claims.
"""

import copy
import json

import pytest

from seed import experience, experience_fork
from seed.core import CoreConfig, SeedCore


NO_BIRTH = {"seed": 0.0}


def _model():
    model = experience.new_state()
    experience.observe(model, "byte", 3, {"x": 0}, policy=NO_BIRTH)
    return model


def _sub(model, mode="byte", signature="x"):
    return model["modes"][mode]["submodels"][signature]


def _plain(model):
    return copy.deepcopy(model)


@pytest.fixture
def integrated_core():
    return SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))


@pytest.mark.parametrize("copy_memory", [False, True])
def test_two_level_core_forks_and_live_future_writes(integrated_core, copy_memory):
    live = integrated_core
    live.memory["experience_model"] = _model()
    frozen = _plain(live.memory)
    first = live._clone_for_eval(copy_memory=copy_memory)
    second = first._clone_for_eval(copy_memory=copy_memory)
    sibling = first._clone_for_eval(copy_memory=copy_memory)
    for core, value in ((live, 4), (first, 5), (second, 6), (sibling, 7)):
        experience.observe(core.ensure_experience(), "byte", value, {"x": value}, policy=NO_BIRTH)
    for core, value in ((live, 4), (first, 5), (second, 6), (sibling, 7)):
        model = core.ensure_experience()
        assert model["updates"] == frozen["experience_model"]["updates"] + 1
        assert [row["target"] for row in _sub(model)["buffer"]] == [3, value]
        assert _sub(model)["unknown"]["counts"] == {"3": 1, str(value): 1}


def test_frozen_snapshot_keeps_its_time_boundary():
    live = _model()
    before = _plain(live)
    modes, sub, buffer = live["modes"], _sub(live), _sub(live)["buffer"]
    snapshot = experience_fork.freeze_model(live)
    assert live["modes"] is modes and _sub(live) is sub and _sub(live)["buffer"] is buffer
    assert type(buffer) is list
    first = experience_fork.fork_model(snapshot)
    experience.observe(live, "byte", 4, {"x": 1}, policy=NO_BIRTH)
    experience.observe(first, "byte", 5, {"x": 2}, policy=NO_BIRTH)
    assert _plain(experience_fork.fork_model(snapshot)) == before
    assert experience.predict(experience_fork.fork_model(snapshot), "byte", {"x": 0}) == experience.predict(before, "byte", {"x": 0})


def test_empty_history_iteration_and_fixed_boundary_after_live_growth():
    live = _model()
    _sub(live)["buffer"] = []
    snapshot = experience_fork.freeze_model(live)
    assert list(_sub(experience_fork.fork_model(snapshot))["buffer"]) == []
    experience.observe(live, "byte", 4, {"x": 1}, policy=NO_BIRTH)
    clone = experience_fork.fork_model(snapshot)
    experience.observe(clone, "byte", 5, {"x": 2}, policy=NO_BIRTH)
    assert [row["target"] for row in _sub(clone)["buffer"]] == [5]
    assert list(_sub(experience_fork.fork_model(copy.deepcopy(snapshot)))["buffer"]) == []


class _NoHistoryWalk(list):
    def __iter__(self):
        raise AssertionError("normal snapshot/fork/observation walked historical buffer")

    def __getitem__(self, index):
        if isinstance(index, slice):
            raise AssertionError("normal snapshot/fork/observation sliced historical buffer")
        return super().__getitem__(index)

    def __deepcopy__(self, memo):
        raise AssertionError("normal snapshot/fork/observation deep-copied history")


def test_large_history_is_never_walked_on_snapshot_fork_or_append(monkeypatch):
    live = _model()
    history = _NoHistoryWalk([None] * 100_000)
    _sub(live)["buffer"] = history
    snapshot = experience_fork.freeze_model(live)
    # A Python deepcopy anywhere in these helpers would defeat the hot path.
    def forbidden(*args, **kwargs):
        raise AssertionError("read-only fork deep-copied memory")
    monkeypatch.setattr(experience_fork.copy, "deepcopy", forbidden)
    for index in range(150):
        clone = experience_fork.fork_memory({"experience_model": live})["experience_model"]
        assert len(_sub(clone)["buffer"]) == 100_000 + index
        experience.observe(live, "byte", 4, {"x": 1}, policy=NO_BIRTH)
        assert len(_sub(clone)["buffer"]) == 100_000 + index
    assert len(_sub(experience_fork.fork_model(snapshot))["buffer"]) == 100_000
    assert _sub(live)["buffer"] is history and len(history) == 100_150


def test_history_chunks_iterate_index_slice_and_export_without_recursion():
    live = _model()
    live = experience_fork.fork_model(live)
    for value in range(140):
        experience.observe(live, "byte", value, {"x": value % 2}, policy=NO_BIRTH)
    buffer = _sub(live)["buffer"]
    expected = [3, *range(140)]
    assert [row["target"] for row in buffer] == expected
    assert buffer[-1]["target"] == 139
    assert [row["target"] for row in buffer[60:70]] == expected[60:70]
    with pytest.raises(IndexError):
        _ = buffer[len(buffer)]
    plain = _plain(live)
    assert type(_sub(plain)["buffer"]) is list
    assert json.loads(json.dumps(plain)) == plain


def _mergeable():
    model = _model()
    view = _sub(model)["views"]["x"]
    view["keys"] = {"a": {"3": 1}, "b": {"3": 2}}
    view["aliases"] = {"old": "a"}
    view["total"] = 3
    return model


def test_merge_owns_count_rows_and_aliases_in_both_directions():
    live = _mergeable()
    before = _plain(live)
    clone = experience_fork.fork_model(live)
    assert experience.merge_equivalent(clone) == 1
    assert _plain(live) == before
    merged = _plain(clone)
    assert experience.merge_equivalent(live) == 1
    assert _plain(clone) == merged
    assert _sub(clone)["views"]["x"]["aliases"] == {"old": "a", "b": "a"}
    experience.observe(clone, "byte", 4, {"x": 0}, policy=NO_BIRTH)
    assert _plain(live) == merged


@pytest.mark.parametrize("bound", ["buffer_size", "max_keys", "max_views", "max_programs", "max_submodels", "max_modes"])
def test_compaction_never_changes_another_fork(bound):
    live = _mergeable()
    experience.observe(live, "byte", 4, {"x": 1, "y": 2})
    experience.observe(live, "other", 5, {"z": 1})
    _sub(live)["programs"] = [
        {"expr": ["const", value], "code": experience._compile(["const", value], 256),
         "weight": 0.1, "prequential_count": 1, "prequential_log_score": 0.0}
        for value in (1, 2)
    ]
    experience.observe(live, "byte", 4, {"x": 1}, policy=NO_BIRTH)
    clone = experience_fork.fork_model(live)
    before = _plain(live)
    result = experience.compact_state(clone, bounds={bound: 1},
                                      policy={"_memory": lambda entries: [True] * len(entries)})
    assert result["met"] and sum(result[k] for k in ("buffer", "view_keys", "views", "programs", "submodels", "modes")) > 0
    assert _plain(live) == before
    assert _plain(clone) != before
    compacted = _plain(clone)
    # The live branch keeps native buffers: its deletion path must detach too.
    experience.compact_state(live, bounds={bound: 1})
    assert _plain(clone) == compacted


def test_rejected_observation_and_compaction_leave_every_branch_unchanged():
    live = _model()
    clone = experience_fork.fork_model(live)
    clone["buffer_size"] = 1
    before = _plain(clone)
    with pytest.raises(MemoryError):
        experience.observe(clone, "byte", 4, {"x": 1},
                           policy={"seed": 0, "_memory": lambda entries: [False] * len(entries)})
    assert _plain(clone) == before
    assert _plain(live) == _model()
    result = experience.compact_state(clone, bounds={"max_keys": 1},
                                     policy={"_memory": lambda entries: [False] * len(entries)})
    assert result["met"]  # already fits; no approvals or copies required
    assert _plain(clone) == before


def test_live_native_buffer_trim_preserves_an_unmodified_snapshot():
    live = _model()
    experience.observe(live, "byte", 4, {"x": 1}, policy=NO_BIRTH)
    before = _plain(live)
    native = _sub(live)["buffer"]
    snapshot = experience_fork.freeze_model(live)
    result = experience.compact_state(live, bounds={"buffer_size": 1})
    assert result["buffer"] == 1
    assert _sub(live)["buffer"] is not native
    assert len(native) == 2
    assert _plain(experience_fork.fork_model(snapshot)) == before
    clone = experience_fork.fork_model(snapshot)
    experience.observe(clone, "byte", 5, {"x": 2}, policy=NO_BIRTH)
    assert [row["target"] for row in _sub(clone)["buffer"]] == [3, 4, 5]
    assert len(_sub(live)["buffer"]) == 1


def test_program_observation_and_numeric_alphabet_are_isolated():
    live = _model()
    live.update(program=[["load", 0, "n"], ["const", 1, 1], ["add", 0, 0, 1],
                         ["store", "n", 0], ["emit", "p.0", 1], ["halt"]],
                program_memory={"n": "0"}, program_fuel=64, program_capacity=4096)
    snapshot = experience_fork.freeze_model(live)
    clone = experience_fork.fork_model(snapshot)
    before = _plain(live)
    assert experience.observe(clone, "action.channel", "1/3", {"x": 0})["status"] == "OBSERVED"
    assert clone["program_memory"]["n"] == "1"
    assert _plain(live) == before
    assert experience.observe(live, "action.channel", "2/3", {"x": 0})["status"] == "OBSERVED"
    assert clone["modes"]["action.channel"]["alphabet"] == ["1/3"]
    assert live["modes"]["action.channel"]["alphabet"] == ["2/3"]
    assert _plain(experience_fork.fork_model(snapshot)) == before


def test_writing_shadow_owns_ordinary_memory(integrated_core):
    live = integrated_core
    live.memory.update(experience_model=_model(), scratch={"rows": [[1]]})
    first = live._clone_for_eval(copy_memory=True)
    second = first._clone_for_eval(copy_memory=True)
    second.memory["scratch"]["rows"][0].append(2)
    assert live.memory["scratch"] == first.memory["scratch"] == {"rows": [[1]]}


@pytest.mark.parametrize("kind", ["program", "rule", "learning_program", "memory", "experience"])
def test_reused_undo_payload_is_owned_across_two_level_forks(integrated_core, kind):
    live = integrated_core
    live.memory["experience_model"] = _model()
    first = live._clone_for_eval()
    second = first._clone_for_eval()
    if kind == "program":
        payload = {"kind": kind, "uid": live.nodes[0].uid, "program": [["halt"]],
                   "machine_state": {"memory": {"n": "0"}}, "machine_inputs": {"x": "1"},
                   "machine_refs": {"memory": {"x": [1]}}}
        def mutate(core):
            node = core.nodes[0]
            node.program.append(["halt"])
            node.machine_state["memory"]["n"] = "2"
            node.machine_inputs["x"] = "2"
            node.machine_refs["memory"]["x"].append(2)
    elif kind == "rule":
        payload = {"kind": kind, "name": "memory", "old": [["halt"]]}
        def mutate(core):
            core.rules["memory"].append(["halt"])
    elif kind == "learning_program":
        payload = {"kind": kind, "program": [["halt"]], "state": {"memory": {"n": "0"}},
                   "inputs": {"x": "1"}, "refs": {"memory": {"x": [1]}},
                   "paths": [["node", 0]], "values": [1]}
        def mutate(core):
            core.learning_program.append(["halt"])
            core.learning_state["memory"]["n"] = "2"
            core.learning_inputs["x"] = "2"
            core.learning_refs["memory"]["x"].append(2)
            core.learning_paths[0].append(1)
            core.learning_values.append(2)
    elif kind == "memory":
        payload = {"kind": kind, "key": "scratch", "existed": True, "old": {"x": [1]}}
        def mutate(core):
            core.memory["scratch"]["x"].append(2)
    else:
        payload = {"kind": kind, "keys": ["program_memory", "epsilon", "absent"],
                   "fields": {"program_memory": {"n": "0"}, "epsilon": 0.2}}
        def mutate(core):
            core.ensure_experience()["program_memory"]["n"] = "2"
    original = copy.deepcopy(payload)
    live_before = live.state_dict()
    first._apply_undo(payload)
    second._apply_undo(payload)
    second_before = second.state_dict()
    mutate(first)
    assert payload == original
    assert second.state_dict() == second_before
    assert live.state_dict() == live_before
    first._apply_undo(payload)
    assert first.state_dict() == second_before


def test_experience_undo_keeps_new_life_and_detaches_roots(integrated_core):
    live = integrated_core
    live.memory["experience_model"] = _model()
    first = live._clone_for_eval()
    second = first._clone_for_eval()
    experience.observe(second.ensure_experience(), "byte", 4, {"x": 1}, policy=NO_BIRTH)
    payload = {"kind": "experience", "keys": ["epsilon", "not_present"], "fields": {"epsilon": 0.2}}
    second._apply_undo(payload)
    assert second.ensure_experience()["updates"] == 2
    assert len(_sub(second.ensure_experience())["buffer"]) == 2
    assert first.ensure_experience()["epsilon"] == live.ensure_experience()["epsilon"] == 0.01
    assert second.ensure_experience()["epsilon"] == 0.2
    assert len(_sub(live.ensure_experience())["buffer"]) == 1


def test_state_dict_still_exports_plain_json(integrated_core):
    core = integrated_core
    core.memory["experience_model"] = _model()
    clone = core._clone_for_eval()
    experience.observe(core.ensure_experience(), "byte", 4, {"x": 1}, policy=NO_BIRTH)
    plain = core.state_dict()
    assert type(_sub(plain["memory"]["experience_model"])["buffer"]) is list
    restored = SeedCore.from_state_dict(json.loads(json.dumps(plain)))
    assert restored.state_dict() == plain
    assert len(_sub(clone.ensure_experience())["buffer"]) == 1
