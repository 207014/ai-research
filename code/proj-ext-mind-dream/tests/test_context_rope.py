"""BUILD_H H2 / SPEC §26.3: programs read history through an on-demand rope;
a suspended frame commits to its opening-time context instead of copying it."""

import pytest

import mind_seed.core as core_module
import mind_seed.runtime as runtime_module
from mind_seed import CoreConfig, SeedCore, SeedRuntime
from mind_seed.checkpoint import CheckpointStore
from mind_seed.history import HistoryStore, blob_name
from mind_seed.schema import Event, canonical_bytes, freeze_json


def lived(capacity, steps, word="w"):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0,
                               event_capacity=capacity))
    for index in range(steps):
        SeedRuntime._event_space(core, 1)
        core.integrate_event(Event(index, "port", "obs", {"word": f"{word}{index}"}, "port"))
    core.memory["note"] = "remember-me"
    return core


def expected_bytes(core):
    return canonical_bytes(freeze_json({"events": core._history_view(),
                                        "memory": freeze_json(core._peek("memory"))}))


def with_program(core, code):
    return core.rewrite_candidate(core.propose_rewrite([{"op": "program", "node": 0, "code": code}]))


def reader(offset):
    return [["const", 0, offset], ["recall", 1, 0], ["emit", "byte", 1],
            ["context_size", 2], ["emit", "size", 2], ["halt"]]


@pytest.mark.parametrize("steps", [0, 8, 13, 61])
def test_rope_bytes_equal_the_canonical_context_at_every_address(steps):
    core = lived(8, steps)
    rope = core.retained_context()
    expected = expected_bytes(core)
    assert len(rope) == len(expected)
    assert bytes(rope) == expected
    assert [rope[address] for address in range(len(rope))] == list(expected)
    with pytest.raises(IndexError):
        rope[len(rope)]


def test_suspended_frame_commits_bounded_context_and_rejects_changes():
    sizes = []
    for steps in (10, 400):
        core = with_program(lived(8, steps), reader(20))
        core.compute({}, fuel=1)
        frame = core.nodes[0].machine_state
        assert not frame["halted"]
        assert set(frame["context"]) == {"events", "head", "length", "live", "memory"}
        sizes.append(len(canonical_bytes(frame["context"])))
    assert max(sizes) < 400
    good = dict(core.nodes[0].machine_state["context"])
    core.nodes[0].machine_state["context"] = {**good, "live": "0" * 64}
    with pytest.raises(ValueError, match="resumed machine context changed"):
        core.compute({}, fuel=16)
    core.nodes[0].machine_state["context"] = {**good, "events": good["events"] + 1000}
    with pytest.raises(ValueError, match="history changed"):
        core.compute({}, fuel=16)


def test_resume_reads_opening_bytes_after_memory_change_and_packing():
    core = lived(8, 13, word="tail")
    opening = expected_bytes(core)
    event_offset = opening.index(b"tail12")
    memory_offset = opening.index(b"remember-me")
    results = []
    for offset in (event_offset, memory_offset):
        subject = with_program(core, reader(offset))
        subject.compute({}, fuel=1)
        assert subject.nodes[0].machine_state["context"]["events"] == 13
        subject.memory["note"] = "changed-after-opening"
        for index in range(13, 13 + 9):
            SeedRuntime._event_space(subject, 1)
            subject.integrate_event(Event(index, "port", "obs", {"word": f"later{index}"}, "port"))
        assert subject.event_segments["count"] > 13
        result = subject.compute({}, fuel=16)
        assert result.status == "Done"
        results.append((int(result.outputs["byte"]), int(result.outputs["size"])))
        assert subject.nodes[0].machine_state["context"] == ""
    assert results == [(opening[event_offset], len(opening)), (opening[memory_offset], len(opening))]


def test_pinned_memory_is_durable_before_commit_and_resumes_in_a_new_process(tmp_path, monkeypatch):
    core = with_program(lived(8, 13), reader(5))
    core.compute({}, fuel=1)
    memory = core.nodes[0].machine_state["context"]["memory"]
    root = CheckpointStore(tmp_path)
    runtime = object.__new__(SeedRuntime)
    runtime.checkpoints = root
    runtime._persist_history_roots({"core": core._state_view()})
    assert root.has_artifact(blob_name(memory))
    fresh = HistoryStore()
    fresh.register_durable(root)
    monkeypatch.setattr(core_module, "DEFAULT_HISTORY_STORE", fresh)
    monkeypatch.setattr(runtime_module, "DEFAULT_HISTORY_STORE", fresh)
    restored = SeedCore.from_state_dict(core._state_view())
    result = restored.compute({}, fuel=16)
    assert result.status == "Done" and int(result.outputs["byte"]) == expected_bytes(core)[5]
