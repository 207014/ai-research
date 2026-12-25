"""Checkpoint _diff: scalar equality follows canonical encoding; ops match hand-derived literals."""

import pytest

from mind_seed.checkpoint import CheckpointStore, _same_json
from mind_seed.schema import canonical_bytes, freeze_json


PAIRS = [
    (0.0, -0.0), (-0.0, -0.0), (0.5, 0.5), (0.1 + 0.2, 0.3), (1, 1.0), (True, 1),
    (False, 0), (True, True), (None, None), (None, 0), ("a", "a"), ("a", "b"),
    (2 ** 70, 2 ** 70), ({"x": 1}, {"x": 1}), ([1, 2], [1, 2]), ({"x": 1}, freeze_json({"x": 1})),
    ([0.0], [-0.0]), (1e-320, 1e-320), (5e-324, -5e-324),
]


@pytest.mark.parametrize("a,b", PAIRS)
def test_same_json_equals_canonical_byte_equality(a, b):
    """Input: tricky scalar/container pairs. Expected: equal iff canonical bytes are equal."""
    assert _same_json(a, b) == (canonical_bytes(a) == canonical_bytes(b))


@pytest.mark.parametrize("a,b", [(float("inf"), float("inf")), (float("nan"), 0.5)])
def test_same_json_still_rejects_non_finite(a, b):
    with pytest.raises(ValueError):
        _same_json(a, b)


@pytest.mark.parametrize("before,after,expected", [
    # Sign of zero encodes differently, so the cell is rewritten.
    ({"w": [0.0, 1.0, 2.0]}, {"w": [-0.0, 1.0, 2.0]},
     [{"op": "set", "path": ["w", 0], "value": -0.0}]),
    ({"w": [0.5, 1.0, 2.0]}, {"w": [0.5, 1.0, 2.0, 3.0]},
     [{"op": "append", "path": ["w"], "values": [3.0]}]),
    # int 1 and float 1.0 are equal in Python but encode as "1" vs "1.0".
    ({"w": [0.5, 1, 2.0]}, {"w": [0.5, 1.0, 2.0]},
     [{"op": "set", "path": ["w", 1], "value": 1.0}]),
    ({"w": [True, 0]}, {"w": [1, False]},
     [{"op": "set", "path": ["w", 0], "value": 1},
      {"op": "set", "path": ["w", 1], "value": False}]),
    ({"a": {"b": [1, [2, 3.5]]}, "c": None}, {"a": {"b": [1, [2, -3.5]]}, "d": "x"},
     [{"op": "remove", "path": ["c"]},
      {"op": "set", "path": ["d"], "value": "x"},
      {"op": "set", "path": ["a", "b", 1, 1], "value": -3.5}]),
    (freeze_json({"w": [0.25, 0.5]}), freeze_json({"w": [0.25, 0.75]}),
     [{"op": "set", "path": ["w", 1], "value": 0.75}]),
])
def test_diff_ops_match_hand_derived_literals(before, after, expected):
    """Input: states differing in sign-of-zero, int/float, bool/int, keys, nesting.
    Expected: byte-identical to the literal op list derived by hand from the diff rules."""
    assert canonical_bytes(CheckpointStore._diff(before, after)) == canonical_bytes(expected)
