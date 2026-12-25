"""Vectorized credit codec gate: byte-identical anchors and a bit-exact matrix view.

Golden CIDs were recorded with the per-cell codec before vectorization
(tmp/golden_cid.py on the pre-change credit.py), so they are an independent
literal source of truth, not recomputed by the code under test.
"""

import hashlib
import struct

import numpy as np
import pytest

from mind_seed.credit import CreditStore
from mind_seed.schema import canonical_bytes

GOLDEN = {
    "plain": ("628ddeca8e0ad441ba5593fc1fdf7679f24b5a218ba2e6dd0fea562a1960d8a5",
              "1b9bef7e35fb581e7a054ff599a7e373325de42cd53d552b8308e2acc507055b", [0, 0]),
    "signed_zero": ("43fead5802b19e9940adf0f7a36cd12557740c9307566e575f900c83004c19b0",
                    "b57ebf9456228bb40016647af0c5952796f9f0b84879d8b616c12049bcc47a37", [0, 0]),
    "subnormal": ("579f0b9edd72689e185e6424d1c01acdd24120751969c7498df8bbfadc6e0efc",
                  "3db99598b02224be4ba06ead3417501ab576d429ec8fd502833e9abd9c771e02", [1, 1]),
    "wide": ("c63b36af91aba41fa840382e764f4e68ff72ed55284660f218ee2a06804f8ad1",
             "b1a7d301fcb60467fde58509aa3509fc4f31f2613015dd465ff84b813cae3ea4", [0, 1]),
    "huge": ("8a81cd04e30f1e2295edc32fcb8bc26d0082532d9ed7a5df20647cf906140459",
             "48c1fa987e50f0c2857c806570de7fddd35032c4d6929b589d65a8cff0297f55", [0, 0]),
}
N, EDGES = 5, 70


def _families(kind):
    def val(i, k):
        x = ((i * 7919 + k * 104729) % 2003 - 1001) / 977.0
        return x * 2.0 ** (((i * 31 + k * 17) % 41) - 20)
    edge = [[val(i, k) for k in range(N)] for i in range(EDGES)]
    bias = [[val(i + 500, k) for k in range(N)] for i in range(N)]
    inp = {"a": [[val(i + 900, k) for k in range(N)] for i in range(N)],
           "b": [[val(i + 1300, k) for k in range(N)] for i in range(N)]}
    gate = {"a": [[val(i + 1700, k) for k in range(N)] for i in range(N)]}
    if kind == "signed_zero":
        for i in range(0, EDGES, 3):
            edge[i] = [-0.0, 0.0, -0.0, 0.0, -0.0]
    if kind == "subnormal":
        edge[10][2] = 5e-324
        bias[1][0] = -2.0 ** -1050
    if kind == "wide":
        edge[65][1] = (0.75, 2000)
        gate["a"][2][3] = (-0.5, -3000)
    if kind == "huge":
        edge[3][3] = 1.7e308
        inp["b"][4][4] = -2.0 ** 1023
    return {"edge": edge, "bias": bias, "input": inp, "gate": gate}


def _as_arrays(families):
    def convert(rows):
        if any(isinstance(cell, tuple) for row in rows for cell in row):
            # Mixed chunk: plain rows as 1D arrays, wide rows stay cell lists.
            return [row if any(isinstance(c, tuple) for c in row) else np.array(row) for row in rows]
        return np.array(rows, dtype=np.float64)
    return {"edge": convert(families["edge"]), "bias": convert(families["bias"]),
            "input": {c: convert(r) for c, r in families["input"].items()},
            "gate": {c: convert(r) for c, r in families["gate"].items()}}


def _publish(families):
    return CreditStore().publish(families, n=N, edge_count=EDGES, input_channels=("a", "b"),
                                 gate_channels=("a",), terminal_clock=7,
                                 edge_uids=list(range(100, 100 + EDGES)),
                                 node_uids=list(range(1, N + 1)))


@pytest.mark.parametrize("kind", sorted(GOLDEN))
@pytest.mark.parametrize("form", ["lists", "arrays"])
def test_anchor_bytes_match_pre_vectorization_golden(kind, form):
    families = _families(kind)
    ref = _publish(families if form == "lists" else _as_arrays(families))
    cid, descriptor_sha, codecs = GOLDEN[kind]
    assert ref.cid == cid
    assert hashlib.sha256(canonical_bytes(dict(ref))).hexdigest() == descriptor_sha
    assert list(ref["segments"]["codecs"]) == codecs


def _bits(value):
    return struct.pack("<d", value)


@pytest.mark.parametrize("kind", ["plain", "signed_zero", "huge"])
def test_matrix_is_bit_exact_read_only_view_of_rows(kind):
    ref = _publish(_families(kind))
    for family, channel in (("edge", None), ("bias", None), ("input", "a"),
                            ("input", "b"), ("gate", "a")):
        matrix = ref.matrix(family, channel)
        rows = ref.rows(family, channel)
        assert matrix.shape == (len(rows), N) and matrix.dtype == np.float64
        assert not matrix.flags.writeable
        for row, line in zip(rows, matrix):
            assert [_bits(v) for v in row] == [_bits(v) for v in line.tolist()]


def test_matrix_is_none_for_a_family_spanning_a_wide_chunk():
    ref = _publish(_families("wide"))
    # Chunk 0 (edge rows 0..63) is F64, chunk 1 (edge 64.. and the rest) is W64.
    assert ref.matrix("edge") is None
    assert ref.matrix("bias") is None and ref.matrix("gate", "a") is None


def test_vectorized_encode_rejects_non_finite_like_the_cell_path():
    families = _as_arrays(_families("plain"))
    families["bias"] = families["bias"].copy()
    families["bias"][2, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        _publish(families)
