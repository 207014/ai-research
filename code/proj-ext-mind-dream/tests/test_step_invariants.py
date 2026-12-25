"""Invariants of the copy-on-write instruction relation and its exact byte count.

Each step must report exactly ``_frame_storage_bytes`` of the frame it returns,
must hand back the untouched previous frame on rejection, and must never let a
later step mutate any earlier frame of the same trajectory.
"""

import copy

import pytest

from mind_seed.machine import (_frame_storage_bytes, _prepare, _ref_binding, _step,
                              ExecutionProof, execute)
from mind_seed.schema import canonical_bytes, freeze_json

LIMIT = 1_048_576


def walk(program, inputs=None, *, refs=None, state=None, memory=None, fuel=512,
         capacity=4096, bits=4096, context=b""):
    inputs = inputs or {}
    cids, store = _ref_binding(refs)
    frame, context_bytes, fuel, capacity = _prepare(
        program, inputs, state=state, memory=memory, fuel=fuel, capacity=capacity,
        bits=bits, context=context, ref_cids=cids)
    size = _frame_storage_bytes(frame)
    trajectory, statuses = [(frame, copy.deepcopy(frame))], []
    status, used = "Running", 0
    while status == "Running" and used < fuel:
        before = frame
        status, frame, delta, size = _step(program, inputs, frame, context_bytes,
                                            capacity=capacity, bits=bits, size=size,
                                            refs=store)
        used += delta
        statuses.append(status)
        assert size == _frame_storage_bytes(frame)
        if status in ("Invalid", "MemoryLimit"):
            assert frame is before and delta == 0
        trajectory.append((frame, copy.deepcopy(frame)))
    for live, snapshot in trajectory:
        assert live == snapshot
    return statuses, frame, size


EVERY_INSTRUCTION = [
    ["const", 0, 3], ["input", 1, "x"], ["store", "m", 0], ["store", "m", 1],
    ["load", 2, "m"], ["context_size", 3], ["const", 5, 1], ["recall", 4, 5],
    ["add", 6, 0, 1], ["sub", 7, 0, 1], ["mul", 8, 0, 1], ["div", 9, 0, 1],
    ["mod", 10, 0, 1], ["lt", 11, 0, 1], ["eq", 12, 0, 1], ["xor", 13, 0, 1],
    ["and", 14, 0, 1], ["or", 15, 0, 1], ["tanh", 16, 1], ["emit", "y", 0],
    ["emit", "y", 1], ["erase", "m"], ["erase", "absent"], ["store", [0], 1],
    ["jz", 17, 26], ["const", 0, 999],
    ["ref_size", 18, "parameters", [0]], ["ref_load", 19, "parameters", [0, 0]],
    ["ref_size", 20, "parameters", [9]], ["const", 21, "12345678901234567890"],
    ["jump", 31], ["halt"],
]


def test_every_instruction_keeps_exact_count_and_unpolluted_trajectory():
    statuses, frame, size = walk(EVERY_INSTRUCTION, {"x": 2}, context=b"ab",
                                 refs={"parameters": [[0.5], []]})
    assert statuses[-1] == "Done" and statuses.count("Running") == len(statuses) - 1
    assert frame["memory"] == {"3": "2"}
    assert frame["outputs"] == {"y": "2"}
    assert frame["registers"]["4"] == str(ord("b"))
    assert frame["registers"]["18"] == "1" and frame["registers"]["20"] == "-1"
    assert frame["registers"]["19"] == "1/2" and "999" not in frame["registers"].values()
    assert frame["steps"] == 31 and frame["context"] == ""
    assert size == _frame_storage_bytes(frame)


def test_running_off_the_end_and_halted_entry_keep_count():
    statuses, frame, size = walk([["const", 0, 1]])
    assert statuses == ["Running", "Done"] and frame["halted"] and frame["steps"] == 1
    status, again, delta, same = _step([["const", 0, 1]], {}, frame, b"",
                                       capacity=4096, bits=4096, size=size)
    assert (status, delta, same) == ("Done", 0, size) and again is frame


@pytest.mark.parametrize("program,context", [
    ([["bogus"]], b""),
    ([["const", 64, 1]], b""),
    ([["recall", 0, 0]], b""),
    ([["const", 0, 1], ["const", 1, 0], ["div", 2, 0, 1]], b""),
    ([["ref_load", 0, "parameters", [5]]], b""),
    ([["jump", 9]], b""),
])
def test_invalid_returns_untouched_previous_frame(program, context):
    statuses, frame, _ = walk(program, context=context, refs={"parameters": [[1]]})
    assert statuses[-1] == "Invalid"
    assert frame["steps"] == len(statuses) - 1


def test_capacity_limit_returns_previous_frame():
    statuses, frame, _ = walk([["const", 0, 1], ["store", "a", 0], ["store", "b", 0]],
                              capacity=1)
    assert statuses == ["Running", "Running", "MemoryLimit"]
    assert frame["memory"] == {"a": "1"} and frame["pc"] == 2


def test_output_limit_returns_previous_frame():
    program = [["emit", f"o{i}", 0] for i in range(257)]
    statuses, frame, _ = walk(program)
    assert statuses[-1] == "MemoryLimit" and len(frame["outputs"]) == 256


def _near_limit_memory():
    # 1036 fillers + a 515-digit pad: the prepared frame encodes LIMIT - 507 bytes.
    memory = {f"f{i:04d}": "9" * 1000 for i in range(1036)}
    memory["pad"] = "9" * 515
    return memory


@pytest.mark.parametrize("width,expected", [(500, "Running"), (501, "MemoryLimit")])
def test_byte_limit_is_exact_at_one_mebibyte(width, expected):
    program = [["store", "k" * width, 0], ["halt"]]
    frame, *_ = _prepare(program, {}, memory=_near_limit_memory(), fuel=4, capacity=4096)
    assert _frame_storage_bytes(frame) == LIMIT - 507
    statuses, frame, size = walk(program, memory=_near_limit_memory(), fuel=1)
    assert statuses == [expected]
    assert size == (LIMIT if expected == "Running" else LIMIT - 507)
    assert execute(program, {}, memory=_near_limit_memory(), fuel=1).status == (
        "Timeout" if expected == "Running" else "MemoryLimit")


def test_resumed_non_text_value_is_counted_by_its_real_encoding():
    program = [["const", 0, 7], ["const", 0, "123456"], ["erase", "n"], ["halt"]]
    first = execute(program, {}, fuel=1, memory={"n": 5})
    state = copy.deepcopy(first.state)
    state["registers"]["0"] = 7
    state["memory"]["n"] = 5
    statuses, frame, _ = walk(program, state=state)
    assert statuses == ["Running", "Running", "Done"]
    assert frame["registers"] == {"0": "123456"} and frame["memory"] == {}


def test_proof_producer_and_checker_agree_after_incremental_count():
    with ExecutionProof() as producer:
        produced = execute(EVERY_INSTRUCTION, {"x": 2}, context=b"ab",
                           refs={"parameters": [[0.5], []]})
    with ExecutionProof(producer.witnesses):
        checked = execute(EVERY_INSTRUCTION, {"x": 2}, context=b"ab",
                          refs={"parameters": [[0.5], []]})
    assert produced.status == checked.status == "Done"
    assert produced.state == checked.state


ACCUMULATE = [["input", 0, "x"], ["load", 1, "n"], ["add", 0, 0, 1],
              ["store", "n", 0], ["emit", "y", 0], ["halt"]]


def _scenario(kind):
    inputs, memory = {"x": 3}, {"n": 4}
    if kind == "fresh":
        return dict(inputs=inputs, memory=memory, fuel=32)
    paused = execute(ACCUMULATE, inputs, memory=memory, fuel=2)
    assert paused.status == "Timeout"
    if kind == "resume_after_timeout":
        return dict(inputs=inputs, state=paused.state, fuel=32)
    done = execute(ACCUMULATE, inputs, state=paused.state, fuel=32)
    assert done.status == "Done"
    return dict(inputs=inputs, state=done.state, fuel=8)


@pytest.mark.parametrize("frozen_program", [False, True])
@pytest.mark.parametrize("kind", ["fresh", "resume_after_timeout", "halted_at_entry"])
def test_frozen_state_memory_and_inputs_execute_byte_identically(kind, frozen_program):
    plain = copy.deepcopy(_scenario(kind))
    frozen = {key: freeze_json(value) if isinstance(value, dict) else value
              for key, value in copy.deepcopy(plain).items()}
    passed = {key: canonical_bytes(value) for key, value in plain.items()}
    program_bytes = canonical_bytes(ACCUMULATE)
    program = freeze_json(ACCUMULATE) if frozen_program else ACCUMULATE
    inputs = plain.pop("inputs")
    expected = execute(ACCUMULATE, inputs, **plain)
    actual = execute(program, frozen.pop("inputs"), **frozen)
    outcome = lambda result: canonical_bytes([result.status, result.state, result.used])
    assert outcome(actual) == outcome(expected)
    assert {key: canonical_bytes(value) for key, value in
            {"inputs": inputs, **plain}.items()} == passed
    assert canonical_bytes(ACCUMULATE) == canonical_bytes(program) == program_bytes
    assert expected.status == "Done"
    assert expected.used == {"fresh": 6, "resume_after_timeout": 4, "halted_at_entry": 0}[kind]
    assert expected.state["memory"] == {"n": "7"}
