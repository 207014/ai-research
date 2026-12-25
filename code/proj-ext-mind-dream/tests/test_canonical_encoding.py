import hashlib
import json
import math
import random
import struct

import pytest

from mind_seed.schema import canonical_bytes, freeze_json


def _reference(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _finite_floats(count, seed):
    rng = random.Random(seed)
    values = []
    while len(values) < count:
        value = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if math.isfinite(value):
            values.append(value)
    return values


EDGE_SCALARS = [
    0.0, -0.0, 1.0, -1.0, 0.1, 1e16, 1e-7, 1e22, 123456789012345680.0, 5e-324,
    2.2250738585072014e-308, 1.7976931348623157e308, -123.456, math.pi,
    0, -1, 2 ** 53 + 1, 2 ** 64, -(2 ** 100), True, False, None,
    "", "a", '"', "\\", "\x00", "\u2028", "中文", "\U0001f600",
]


@pytest.mark.parametrize("value", EDGE_SCALARS, ids=repr)
def test_scalar_bytes_match_the_canonical_json_reference(value):
    assert canonical_bytes(value) == _reference(value)


def test_random_finite_float_bits_match_the_reference():
    for value in _finite_floats(20000, seed=11):
        assert canonical_bytes(value) == _reference(value), value


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_refused_like_the_reference(value):
    with pytest.raises(ValueError):
        _reference(value)
    with pytest.raises(ValueError):
        canonical_bytes(value)
    with pytest.raises(ValueError):
        freeze_json({"x": [value]})


def test_frozen_tree_encoding_matches_the_reference():
    floats = _finite_floats(500, seed=5)
    value = {"z": floats[:250], "a": {"n": [1, -2, 2 ** 70], "s": "中\"\n", "b": [True, False, None]},
             "m": [[x, -x] for x in floats[250:]], "e": {}, "l": []}
    frozen = freeze_json(value)
    assert frozen.encoded() == _reference(value)
    assert frozen.byte_length == len(_reference(value))


def _nodes(value):
    yield value
    children = value.values() if isinstance(value, dict) else value
    for child in children:
        if isinstance(child, (dict, list)):
            yield from _nodes(child)


def test_every_node_of_a_mixed_tree_with_shared_frozen_branches_matches_the_reference():
    floats = _finite_floats(64, seed=9)
    shared = freeze_json({"w": floats[:16], "k": [{"x": floats[16]}, 3, None]})
    value = {"head": [shared, 1.5, shared, "t", [], {}], "mid": {"s": shared, "v": floats[17:40]},
             "tail": [[shared], [[floats[40]], shared, False]], "k": [shared]}
    frozen = freeze_json(value)
    assert frozen["head"][0] is shared and frozen["mid"]["s"] is shared
    for node in _nodes(frozen):
        reference = _reference(node)
        assert node.encoded() == reference
        assert node.byte_length == len(reference)
        assert node.digest() == hashlib.sha256(reference).hexdigest()
