"""C2 slice 1: program RawRef read-only ABI (ULTIMATE protocol §8).

Expectations are hardcoded literals: gate 1 digests were recorded from the
pre-change machine with empty refs; gates 2-6 are hand-computed from the written
snapshot. Nothing here recomputes an expectation with the implementation under
test. Only machine.py / experience.py / schema.py(digest cache) are exercised.
"""
import copy

import pytest

from mind_seed.machine import execute, ExecutionProof, ProofError
from mind_seed.schema import sha256_json, canonical_bytes


# --- gate 1: pre-change empty-refs literals (recorded before any edit) ---
P1 = [
    ["context_size", 0], ["const", 1, 0], ["recall", 2, 1], ["add", 3, 0, 2],
    ["store", "m", 3], ["load", 4, "m"], ["emit", "value", 4], ["halt"],
]
P2 = [
    ["input", 0, "x"], ["const", 1, 1], ["add", 0, 0, 1], ["emit", "value", 0], ["halt"],
]
BINDING_P1 = "aeb7a528e8fab594419c45be85044e94c273497a478c7c000fa0817f040dfb64"
BINDING_P2 = "1e5aa536fb25f82c6e007365759ba2bee12852bb4439671dddfa074342dee75c"
FRAME_P1_SHA = "8c6f26f02aff6bc2f89a062f0332023358c5ef6408fec36e6a6182aa23330062"
FRAME_P2_SHA = "85c512477057fdd244da7ff0ae7c0c062a6ce179eaeee1603ef696d95deca70f"
WITNESS_SHA = "413b933487774507ec2eb4b31e1d1ef23410a09a2bedab77b2e2a28be563a3d9"
WITNESS_BYTES = 1326

# --- gates 2-6: handwritten snapshot and its recorded content id ---
SNAP = {"w": [0.5, -2], "name": "ab"}
REFS = {"graph": SNAP}
CID_GRAPH = "e236f5f321a2bed15c617055be373a28bd2b75177ee8622dd50821b77145a69a"


def _run(program, refs=REFS, *, fuel=64, inputs=None, state=None):
    return execute(program, inputs or {}, refs=refs, fuel=fuel, capacity=64, state=state)


def _emit_value(program, refs=REFS):
    return _run(program, refs).outputs.get("v")


# ---------------------------------------------------------------- gate 1
def test_empty_refs_binding_frame_witness_byte_identical_to_prechange():
    r1 = execute(P1, {"x": "5"}, memory={"seed": "1"}, fuel=64, capacity=64, context=b"abc")
    r2 = execute(P2, {"x": "5"}, fuel=64, capacity=64)
    assert r1.state["binding"] == BINDING_P1
    assert r2.state["binding"] == BINDING_P2
    assert sha256_json(r1.state) == FRAME_P1_SHA
    assert sha256_json(r2.state) == FRAME_P2_SHA
    assert (r1.status, r1.used, r1.outputs) == ("Done", 8, {"value": "100"})
    assert (r2.status, r2.used, r2.outputs) == ("Done", 5, {"value": "6"})
    assert "refs" not in r1.state and "refs" not in r2.state
    with ExecutionProof() as producer:
        execute(P1, {"x": "5"}, memory={"seed": "1"}, fuel=64, capacity=64, context=b"abc")
        execute(P2, {"x": "5"}, fuel=64, capacity=64)
    witnesses = producer.witnesses
    assert sha256_json(witnesses) == WITNESS_SHA
    assert len(canonical_bytes(witnesses)) == WITNESS_BYTES
    assert [w["kernel"] for w in witnesses] == ["bound-context-step/1", "bound-context-step/1"]
    assert all("refs" not in w for w in witnesses)


def test_empty_refs_and_none_refs_are_equivalent():
    program = [["input", 0, "x"], ["emit", "v", 0], ["halt"]]
    a = execute(program, {"x": "7"}, fuel=16)
    b = execute(program, {"x": "7"}, fuel=16, refs=None)
    c = execute(program, {"x": "7"}, fuel=16, refs={})
    assert a.state == b.state == c.state
    assert a.outputs == {"v": "7"}


# ---------------------------------------------------------------- gate 2
@pytest.mark.parametrize("path, expected", [
    (["w"], "2"),            # list element count
    (["name"], "2"),         # string UTF-8 byte count
    (["x"], "-1"),           # missing path -> -1 (presence distinction)
    ([], "2"),               # root container element count
    (["w", 0], "1"),         # scalar leaf size 1
])
def test_ref_size_literals(path, expected):
    assert _emit_value([["ref_size", 0, "graph", path], ["emit", "v", 0], ["halt"]]) == expected


@pytest.mark.parametrize("path, expected", [
    (["w", 1], "-2"),        # number leaf original value
    (["w", 0], "1/2"),       # 0.5 as exact machine number
    (["name", 0], "97"),     # string UTF-8 byte at index 0 ('a')
    (["name", 1], "98"),     # 'b'
])
def test_ref_load_literals(path, expected):
    assert _emit_value([["ref_load", 0, "graph", path], ["emit", "v", 0], ["halt"]]) == expected


@pytest.mark.parametrize("path", [["w"], ["name"], ["x"], []])
def test_ref_load_container_string_missing_are_invalid(path):
    result = _run([["ref_load", 0, "graph", path], ["emit", "v", 0], ["halt"]])
    assert result.status == "Invalid"


def test_ref_load_bool_null_number_literals():
    misc = {"misc": {"flag": True, "nothing": None, "num": 3}}
    for path, expected in [(["flag"], "1"), (["nothing"], "0"), (["num"], "3")]:
        assert _emit_value([["ref_load", 0, "misc", path], ["emit", "v", 0], ["halt"]], misc) == expected


def test_ref_size_missing_role_is_minus_one():
    assert _emit_value([["ref_size", 0, "absent", []], ["emit", "v", 0], ["halt"]]) == "-1"


# ---------------------------------------------------------------- gate 3
def test_register_index_traversal_sums_w_to_literal():
    loop = [
        ["const", 0, 0], ["const", 1, 0], ["ref_size", 2, "graph", ["w"]],
        ["ref_load", 3, "graph", ["w", [0]]], ["add", 1, 1, 3], ["const", 4, 1],
        ["add", 0, 0, 4], ["lt", 5, 0, 2], ["jz", 5, 10], ["jump", 3],
        ["emit", "v", 1], ["halt"],
    ]
    result = _run(loop)
    assert result.status == "Done"
    assert result.outputs["v"] == "-3/2"   # 0.5 + (-2)
    assert result.used == 18


def test_register_role_and_sorted_key_dict_index():
    # role selected via [reg]; dict integer index navigates sorted keys.
    refs = {"0": {"b": 2, "a": 1, "c": 3}}
    program = [
        ["const", 0, 0],                       # r0 = 0 -> role "0"
        ["ref_load", 1, [0], [0]],             # sorted keys [a,b,c][0] = a = 1
        ["emit", "v", 1], ["halt"],
    ]
    assert _emit_value(program, refs) == "1"
    program2 = [["ref_load", 0, "0", [1]], ["emit", "v", 0], ["halt"]]  # b = 2
    assert _emit_value(program2, refs) == "2"


def test_ref_path_depth_bound_is_invalid():
    deep = ["w"] + [0] * 33   # 34 elements > shared depth bound 32
    result = _run([["ref_size", 0, "graph", deep], ["emit", "v", 0], ["halt"]])
    assert result.status == "Invalid"


def test_ref_instruction_without_refs_is_invalid():
    result = execute([["ref_size", 0, "graph", ["w"]], ["halt"]], {}, fuel=16)
    assert result.status == "Invalid"


# ---------------------------------------------------------------- gate 4
def test_resume_same_refs_continues_and_changed_snapshot_rejected():
    program = [["ref_load", 0, "graph", ["w", 0]], ["emit", "v", 0], ["halt"]]
    partial = execute(program, {}, refs=REFS, fuel=1, capacity=64)
    assert partial.status == "Timeout"
    resumed = execute(program, {}, state=partial.state, refs=REFS, fuel=10, capacity=64)
    assert resumed.status == "Done" and resumed.outputs["v"] == "1/2"
    changed = {"graph": {"w": [0.5, -3], "name": "ab"}}
    with pytest.raises(ValueError, match="resumed machine program or input changed"):
        execute(program, {}, state=partial.state, refs=changed, fuel=10, capacity=64)


def test_frame_carries_only_cid_not_snapshot_content():
    program = [["ref_load", 0, "graph", ["w", 0]], ["emit", "v", 0], ["halt"]]
    frame = execute(program, {}, refs=REFS, fuel=1, capacity=64).state
    assert frame["refs"] == {"graph": CID_GRAPH}
    encoded = canonical_bytes(frame)
    assert b'"ab"' not in encoded
    assert b'"w"' not in encoded
    assert b'"name"' not in encoded


# ---------------------------------------------------------------- gate 5
def test_ref_proof_kernel_commitment_and_tamper_rejection():
    program = [["ref_size", 0, "graph", ["w"]], ["emit", "v", 0], ["halt"]]
    with ExecutionProof() as producer:
        execute(program, {}, refs=REFS, fuel=64)
    witnesses = producer.witnesses
    assert witnesses[0]["kernel"] == "bound-ref-step/2"
    assert witnesses[0]["refs"] == {"graph": CID_GRAPH}
    with ExecutionProof(witnesses) as checker:
        checked = execute(program, {}, refs=REFS, fuel=64)
    assert checked.outputs["v"] == "2"

    tampered = copy.deepcopy(witnesses)
    tampered[0]["refs"]["graph"] = "0" * 64
    with pytest.raises(ProofError):
        with ExecutionProof(tampered) as checker:
            execute(program, {}, refs=REFS, fuel=64)

    # Different snapshot content under the original commitment is also rejected.
    with pytest.raises(ProofError):
        with ExecutionProof(witnesses) as checker:
            execute(program, {}, refs={"graph": {"w": [0.5, -3], "name": "ab"}}, fuel=64)


def test_empty_refs_proof_still_uses_legacy_kernel():
    with ExecutionProof() as producer:
        execute(P2, {"x": "5"}, fuel=64)
    assert producer.witnesses[0]["kernel"] == "bound-context-step/1"
    assert "refs" not in producer.witnesses[0]


def test_ref_proof_dag_reuse_checks():
    program = [["ref_load", 0, "graph", ["w", 1]], ["emit", "v", 0], ["halt"]]
    with ExecutionProof() as producer:
        execute(program, {}, refs=REFS, fuel=64)
        execute(program, {}, refs=REFS, fuel=64)   # identical invocation -> DAG reference
    witnesses = producer.witnesses
    with ExecutionProof(witnesses) as checker:
        first = execute(program, {}, refs=REFS, fuel=64)
        second = execute(program, {}, refs=REFS, fuel=64)
    assert first.outputs["v"] == "-2"
    assert second.outputs["v"] == "-2"


# ---------------------------------------------------------------- gate 6
def test_store_to_role_name_writes_memory_not_reference():
    program = [
        ["const", 0, 99], ["store", "graph", 0],
        ["ref_load", 1, "graph", ["w", 0]], ["emit", "v", 1], ["halt"],
    ]
    result = _run(program)
    assert result.outputs["v"] == "1/2"             # reference unchanged
    assert result.state["memory"]["graph"] == "99"  # store wrote ordinary memory
    assert result.state["refs"]["graph"] == CID_GRAPH


def test_erase_role_name_does_not_touch_reference():
    program = [
        ["erase", "graph"], ["ref_load", 0, "graph", ["w", 1]], ["emit", "v", 0], ["halt"],
    ]
    result = _run(program)
    assert result.outputs["v"] == "-2"
    assert result.state["refs"]["graph"] == CID_GRAPH